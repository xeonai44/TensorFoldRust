//! Host fixtures shared by the lanes walks deferred from unmerged ADR-574:
//! the `FakeDrafter` / `Strict` target / `run` driver mirror of
//! `zig/src/core/lanes/drafted_test.zig` (`:19`, `:144`, `:259`-`:333`).
//!
//! Test-only. Labelled adaptations: upstream's pointer handles (`*Fake`,
//! `*FakeDrafter`, `Backend` value copies) become `Rc<RefCell<Fake>>`,
//! `Rc<RefCell<HeadState>>` and a `first_before_draft` / `penalties` flag on
//! `Strict`; the fake target reads rows through `Features.buffer` with a
//! test-local slice, exactly like `tests/harness/mod.rs`.

#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use crate::backend::{Backend, DraftRequest, Dtype, Features, Feed, Space, Verified, Window};
use crate::config::{Config, Cost, Model};
use crate::drafted::Drafted;
use crate::drafter::{Absorb, Drafter, Facts, Hold};
use crate::engine::Engine;
use crate::fake::{self, Fake, next};
use crate::stream::{Held, Reuse, Spec, Stream};
use crate::{Error, FixedClock, Sampling};

/// The taps the fake drafter reads (drafted_test.zig:38).
const TAPS: [u32; 3] = [44, 47, 49];
/// A row the drafter has no state for (drafted_test.zig:39).
const UNSEEN: u32 = fake::VOCAB + 1;

/// What the fake drafter holds per stream (drafted_test.zig:37 Lane).
#[derive(Default)]
struct Lane {
    history: Vec<u32>,
    held: Vec<u32>,
}

/// The fake drafter's mutable counters and lanes (shared by clones).
#[derive(Default)]
pub(crate) struct HeadState {
    lanes: HashMap<usize, Lane>,
    opens: u32,
    absorbs: u32,
    proposed_absorbs: u32,
    holds: u32,
    helds: u32,
    releases: u32,
    widest_hold: usize,
    rows: u64,
    prompt_rows: u64,
    live_rows: u64,
    ordered: bool,
    first_start: Option<u64>,
}

fn injected(name: &str) -> Error {
    Error::Backend(name.to_owned())
}

/// Rebuilds a stream's history from the target's features and drafts its next
/// tokens, now and then wrong (drafted_test.zig:19 FakeDrafter).
#[derive(Clone)]
pub(crate) struct FakeDrafter {
    state: Rc<RefCell<HeadState>>,
    facts: Facts<'static>,
}

impl Default for FakeDrafter {
    fn default() -> FakeDrafter {
        FakeDrafter::with_facts(Facts {
            depth: 6,
            step_ms: 0.5,
            ..Facts::default()
        })
    }
}

impl FakeDrafter {
    /// A fake drafter carrying the given facts.
    pub(crate) fn with_facts(facts: Facts<'static>) -> FakeDrafter {
        FakeDrafter {
            state: Rc::new(RefCell::new(HeadState {
                ordered: true,
                ..HeadState::default()
            })),
            facts,
        }
    }

    pub(crate) fn holds(&self) -> u32 {
        self.state.borrow().holds
    }

    pub(crate) fn helds(&self) -> u32 {
        self.state.borrow().helds
    }

    pub(crate) fn live_rows(&self) -> u64 {
        self.state.borrow().live_rows
    }

    pub(crate) fn opens(&self) -> u32 {
        self.state.borrow().opens
    }

    pub(crate) fn absorbs(&self) -> u32 {
        self.state.borrow().absorbs
    }

    pub(crate) fn releases(&self) -> u32 {
        self.state.borrow().releases
    }

    pub(crate) fn first_start(&self) -> Option<u64> {
        self.state.borrow().first_start
    }
}

impl Drafter for FakeDrafter {
    fn taps(&self) -> &[u32] {
        &TAPS
    }

    fn facts(&self) -> Facts<'_> {
        self.facts
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        let mut state = self.state.borrow_mut();
        state.opens += 1;
        if state.lanes.contains_key(&(s as usize)) {
            return Err(injected("OpenedTwice"));
        }
        state.lanes.insert(s as usize, Lane::default());
        state.first_start = None;
        Ok(())
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        let mut state = self.state.borrow_mut();
        state.absorbs += 1;
        for it in items {
            if it.propose {
                state.proposed_absorbs += 1;
            }
            let f = it.features;
            if f.space != Space::Host
                || f.dtype != Dtype::U32
                || f.row_bytes != 4
                || it.follow.len() != f.rows as usize
                || f.ready.is_some()
            {
                return Err(injected("Shape"));
            }
            // SAFETY: the feature view is the strict target's live snapshot
            // rows, as `Features` promises (drafted_test.zig:87).
            let rows: &[u32] = unsafe {
                std::slice::from_raw_parts((f.buffer + f.offset) as *const u32, f.rows as usize)
            };
            if state.first_start.is_none() {
                state.first_start = Some(it.start);
            }
            let l = state
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            while l.history.len() < it.start as usize {
                l.history.push(UNSEEN);
            }
            l.history.truncate(it.start as usize);
            l.history.extend_from_slice(rows);
            for (a, b) in it.follow[..it.follow.len() - 1].iter().zip(&rows[1..]) {
                if a != b {
                    return Err(injected("FollowMismatch"));
                }
            }
            state.rows += u64::from(f.rows);
            if it.prompt {
                state.prompt_rows += u64::from(f.rows);
            } else {
                state.live_rows += u64::from(f.rows);
            }
        }
        Ok(())
    }

    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        let mut state = self.state.borrow_mut();
        state.holds += 1;
        state.widest_hold = state.widest_hold.max(items.len());
        for it in items {
            let l = state
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            // the row before `pending` must be one it absorbed (hold's
            // contract): no drafting from nothing
            if l.history.len() + 1 != it.position as usize {
                return Err(injected("PositionMismatch"));
            }
            if l.history.is_empty() || l.history.last() == Some(&UNSEEN) {
                return Err(injected("NoRowToDraftFrom"));
            }
            let mut guess = l.history.clone();
            guess.push(it.pending);
            l.held.clear();
            for j in 0..it.depth {
                let at = it.position + u64::from(j);
                // SAFETY: the hold's stream is live under the crate's
                // invariants.
                let sampling: Option<Sampling> = unsafe { (*it.stream).sampling };
                let mut t = next(&guess, sampling, at);
                if at.wrapping_mul(2654435761).wrapping_add(u64::from(j)) % 5 == 0 {
                    t = (t + 1) % fake::VOCAB;
                }
                l.held.push(t);
                guess.push(t);
            }
        }
        Ok(())
    }

    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        let mut state = self.state.borrow_mut();
        state.helds += 1;
        for (s, o) in streams.iter().zip(out.iter_mut()) {
            let l = state
                .lanes
                .get(&(*s as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            if l.held.len() < o.len() {
                return Err(injected("TooFewDrafts"));
            }
            o.copy_from_slice(&l.held[..o.len()]);
        }
        Ok(())
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        let mut state = self.state.borrow_mut();
        state.releases += 1;
        state.lanes.remove(&(s as usize));
    }
}

/// A drafter whose `tree` entry answers a stale one-node tree `[96]`
/// (`root_copy_test.zig:49` Stale).
pub(crate) struct Stale {
    pub(crate) inner: FakeDrafter,
}

impl Drafter for Stale {
    fn taps(&self) -> &[u32] {
        self.inner.taps()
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
        self.inner.hold_legacy(items)
    }

    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        self.inner.held(streams, out)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s)
    }

    fn tree(&mut self, _s: *mut Stream<'_>) -> Result<Option<Held>, Error> {
        Ok(Some(Held {
            count: 1,
            tokens: Some(vec![96]),
            parents: None,
        }))
    }
}

/// A backend over a shared fake target, so a walk can change `Fake.pattern`
/// between steps while the strict target owns the backend (upstream keeps
/// `*Fake` beside `Strict`).
pub(crate) struct SharedFake(pub(crate) Rc<RefCell<Fake>>);

impl Backend for SharedFake {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.0.borrow_mut().prefill(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.0.borrow_mut().first(s, position)
    }
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.0.borrow_mut().first_masked(s, position, mask)
    }
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.0.borrow_mut().queue(s, feed, position)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.0.borrow_mut().read(handle)
    }
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.0.borrow_mut().verify(windows, out)
    }
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.0.borrow_mut().keep(windows, paths)
    }
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.0.borrow_mut().draft(requests)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.0.borrow_mut().release(s);
    }
}

/// The fake target holding features as `Features` promises (a keep overwrites
/// what it drops), refusing anything else (drafted_test.zig:144 Strict).
pub(crate) struct Strict {
    inner: Box<dyn Backend>,
    snaps: HashMap<usize, Snap>,
    /// Feature reads outside the valid rows (shared with the walk).
    pub(crate) refused: Rc<Cell<u32>>,
    taps: [u32; 8],
    tap_count: usize,
    /// Upstream's vtable-copy flags (`root_copy_test.zig:48` sets this on the
    /// backend value handed to `Drafted.init`).
    pub(crate) first_before_draft: bool,
    pub(crate) penalties: bool,
}

#[derive(Default)]
struct Snap {
    start: u64,
    rows: Vec<u32>,
    valid: usize,
}

/// A row a keep dropped (drafted_test.zig:152).
const POISON: u32 = 0xdead;

impl Strict {
    /// A strict target over a fresh fake.
    pub(crate) fn new() -> Strict {
        Strict::with_shared(Rc::new(RefCell::new(Fake::new())))
    }

    /// A strict target over a shared fake (so the walk keeps its handle).
    pub(crate) fn with_shared(fake: Rc<RefCell<Fake>>) -> Strict {
        Strict::with_inner(Box::new(SharedFake(fake)))
    }

    pub(crate) fn with_inner(inner: Box<dyn Backend>) -> Strict {
        Strict {
            inner,
            snaps: HashMap::new(),
            refused: Rc::new(Cell::new(0)),
            taps: [0; 8],
            tap_count: 0,
            first_before_draft: false,
            penalties: false,
        }
    }

    fn snap(&mut self, s: *mut Stream<'_>) -> &mut Snap {
        self.snaps.entry(s as usize).or_default()
    }
}

impl Backend for Strict {
    fn has_prepare_features(&self) -> bool {
        true
    }

    fn has_features(&self) -> bool {
        true
    }

    fn has_first_masked(&self) -> bool {
        true
    }

    fn first_before_draft(&self) -> bool {
        self.first_before_draft
    }

    fn penalties(&self) -> bool {
        self.penalties
    }

    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.prefill(s)?;
        // SAFETY: the caller passes a live stream.
        let stream = unsafe { &*s };
        let sn = self.snap(s);
        sn.start = u64::from(stream.cached);
        sn.rows.clear();
        sn.rows
            .extend_from_slice(&stream.prompt()[stream.cached as usize..]);
        sn.valid = sn.rows.len();
        Ok(())
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.inner.first(s, position)
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.inner.first_masked(s, position, mask)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.snap(s).valid = 0;
        self.inner.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.inner.verify(windows, out)?;
        for w in windows {
            // Drafted hands host tokens, never held drafts.
            if w.held != 0 {
                return Err(injected("HeldReachedTarget"));
            }
            let sn = self.snap(w.stream);
            sn.start = w.positions[0] - 1;
            sn.rows.clear();
            sn.rows.push(w.pending);
            sn.rows.extend_from_slice(w.tokens);
            sn.valid = sn.rows.len();
        }
        Ok(())
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.keep(windows, paths)?;
        for (w, path) in windows.iter().zip(paths) {
            let sn = self.snap(w.stream);
            sn.valid = sn.valid.min(path.len());
            sn.rows[sn.valid..].fill(POISON);
        }
        Ok(())
    }

    fn draft(&mut self, _requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        Err(injected("TargetDraftCalled"))
    }

    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        if !self.snaps.is_empty() {
            return Err(injected("PreparedAfterForward"));
        }
        self.taps[..taps.len()].copy_from_slice(taps);
        self.tap_count = taps.len();
        Ok(())
    }

    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        if taps != &self.taps[..self.tap_count] {
            return Err(injected("TapsNotPrepared"));
        }
        let Some(sn) = self.snaps.get(&(s as usize)) else {
            return Err(injected("UnknownStream"));
        };
        if start < sn.start || start + u64::from(count) > sn.start + sn.valid as u64 {
            self.refused.set(self.refused.get() + 1);
            return Err(injected("RowsNotHeld"));
        }
        Ok(Features {
            buffer: sn.rows.as_ptr() as u64,
            offset: (start - sn.start) * 4,
            rows: count,
            row_bytes: 4,
            space: Space::Host,
            dtype: Dtype::U32,
            device: 0,
            ready: None,
            normalized: None,
        })
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s);
        self.snaps.remove(&(s as usize));
    }
}

/// The run mode (drafted_test.zig:259).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Plain,
    Wrapped,
    WrappedEarly,
}

/// One run's case (drafted_test.zig:260).
#[derive(Clone, Copy)]
pub(crate) struct Case<'a> {
    pub(crate) root_copies: bool,
    pub(crate) prompt: &'a [u32],
    pub(crate) max_new: u32,
    pub(crate) sampling: Option<Sampling>,
    pub(crate) drafts: bool,
    pub(crate) restored: u32,
    pub(crate) grammar: Option<*mut crate::grammar::Constraint>,
}

impl<'a> Default for Case<'a> {
    fn default() -> Case<'a> {
        Case {
            root_copies: false,
            prompt: &[],
            max_new: 40,
            sampling: None,
            drafts: true,
            restored: 0,
            grammar: None,
        }
    }
}

/// What a run left (drafted_test.zig:261).
pub(crate) struct Out {
    pub(crate) tokens: Vec<Vec<u32>>,
    pub(crate) drafted: u64,
    pub(crate) accepted: u64,
    pub(crate) cached: u32,
    pub(crate) head: FakeDrafter,
    pub(crate) rounds: u64,
}

/// The model the driver starts from (drafted_test.zig:270).
pub(crate) fn base() -> Model<'static> {
    static COSTS: std::sync::LazyLock<Vec<Cost>> = std::sync::LazyLock::new(|| {
        (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 5.0 + 0.8 * f64::from(w),
            })
            .collect()
    });
    Model {
        exact_width: 16,
        gpu_tokens: true,
        window_costs: COSTS.as_slice(),
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 8,
        ..Model::default()
    }
}

/// The engine over either the plain target or the wrapped one.
#[allow(clippy::large_enum_variant)]
enum Under {
    Plain(Fake),
    Wrapped(Drafted<'static>),
}

impl Under {
    fn backend(&mut self) -> &mut (dyn Backend + '_) {
        match self {
            Under::Plain(f) => f,
            Under::Wrapped(d) => d,
        }
    }
}

/// Runs every case to completion in `mode`, returning the tokens and the
/// counters (drafted_test.zig:278 run).
///
/// # Panics
/// Any refusal of the engine, the fake or the drafter.
pub(crate) fn run(cases: &[Case<'_>], mode: Mode, batched: bool) -> Out {
    let head = FakeDrafter::with_facts(Facts {
        depth: 6,
        step_ms: 0.5,
        batched,
        lazy_rows: 0,
        ..Facts::default()
    });
    let mut under: Under = if mode == Mode::Plain {
        Under::Plain(Fake::new())
    } else {
        let mut strict = Strict::new();
        strict.first_before_draft = mode == Mode::WrappedEarly;
        strict.penalties = mode == Mode::WrappedEarly;
        Under::Wrapped(Drafted::init(Box::new(strict), Box::new(head.clone())).unwrap())
    };
    if let Under::Wrapped(d) = &under {
        assert_eq!(
            d.first_before_draft(),
            mode == Mode::WrappedEarly,
            "wrapped first_before_draft"
        );
        assert_eq!(
            d.penalties(),
            mode == Mode::WrappedEarly,
            "wrapped penalties"
        );
    }
    let cfg = {
        let mut m = base();
        m.root_copies = cases[0].root_copies;
        let shaped = match &under {
            Under::Plain(_) => m,
            Under::Wrapped(d) => d.facts(m),
        };
        Config::new(&shaped, 16, 15).unwrap()
    };
    let mut clock = FixedClock::default();
    let backend = under.backend();
    let mut engine = Engine::init(&cfg, backend, &mut clock);
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    let mut saver = Fake::new();
    let mut saved_ptrs: Vec<*mut Vec<u32>> = Vec::new();
    for c in cases {
        let saved: *mut core::ffi::c_void = if c.restored > 0 {
            let mut early = Stream::init(Spec {
                eos: &[96],
                ..Spec::new("early", &c.prompt[..c.restored as usize], 1)
            });
            saver.prefill(&mut early).unwrap();
            // SAFETY: `early` is live and owned here; the saved state is
            // dropped after the engine finishes.
            let saved = unsafe { saver.save_for_test(&mut early, c.restored) }.unwrap();
            saved_ptrs.push(saved);
            saver.release(&mut early);
            saved as *mut core::ffi::c_void
        } else {
            std::ptr::null_mut()
        };
        let proposer: Option<Box<dyn crate::proposer::Proposer>> = if c.drafts {
            Some(Box::new(
                crate::proposer::SuffixLookup::new(crate::proposer::Params {
                    min_match: 4,
                    ..crate::proposer::Params::default()
                })
                .unwrap(),
            ))
        } else {
            None
        };
        let mut s = Box::new(Stream::init(Spec {
            eos: &[96],
            sampling: c.sampling,
            drafts: c.drafts,
            proposer,
            reuse: Reuse {
                saved,
                at: c.restored,
                ..Reuse::default()
            },
            grammar: c.grammar,
            ..Spec::new("s", c.prompt, c.max_new)
        }));
        // SAFETY: the boxed stream is stable and the engine adopts it.
        unsafe { engine.add_stream(&mut *s) }.unwrap();
        streams.push(s);
    }
    let mut rounds: u64 = 0;
    while engine.active_count() > 0 {
        engine.step().unwrap();
        rounds += 1;
    }
    let mut out = Out {
        tokens: Vec::new(),
        drafted: 0,
        accepted: 0,
        cached: streams[0].cached,
        head,
        rounds,
    };
    for s in &streams {
        out.tokens.push(s.emitted().to_vec());
        out.drafted += s.drafted;
        out.accepted += s.accepted;
    }
    drop(engine);
    drop(streams);
    for p in saved_ptrs {
        // SAFETY: each pointer came from `save_for_test` above and is dropped
        // once, after the streams that read it are gone.
        unsafe { saver.drop_saved(p) };
    }
    out
}
