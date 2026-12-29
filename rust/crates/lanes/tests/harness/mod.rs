//! The drafted family's test fixtures (upstream `drafted_test.zig`): a fake
//! drafter that rebuilds a stream's history from the target's features and
//! drafts its next tokens, now and then wrong.
//!
//! Port of the `FakeDrafter` half of `zig/src/core/lanes/drafted_test.zig`
//! (599 lines with its walks). The `Strict` backend and the walks follow.

#![allow(dead_code)]

use std::collections::HashMap;

use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{
    Backend as DrafterBackend, DraftRequest, Dtype, Features, Feed, Space, Verified, Window,
};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::fake::{self, Fake, next};
use tensorfold_lanes::stream::{Reuse, Spec, Stream};
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::grammar::Constraint;
use tensorfold_lanes::proposer::{Params, SuffixLookup};

/// What a lane keeps: the history rebuilt from the target's rows and the
/// drafts held (drafted_test.zig:37 Lane).
#[derive(Default)]
struct Lane {
    history: Vec<u32>,
    held: Vec<u32>,
}

/// How a fake call fails (drafted_test.zig:21).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fail {
    #[default]
    None,
    Open,
    Absorb,
}

/// The taps the fake drafter reads (drafted_test.zig:38).
const TAPS: [u32; 3] = [44, 47, 49];
/// A row the drafter has no state for (restored by prompt reuse)
/// (drafted_test.zig:39).
const UNSEEN: u32 = fake::VOCAB + 1;

/// Rebuilds a stream's history from the target's features and drafts its next
/// tokens, now and then wrong (drafted_test.zig:19 FakeDrafter).
pub struct FakeDrafter {
    lanes: HashMap<usize, Lane>,
    pub fail: Fail,
    facts: Facts<'static>,
    /// The optional `chances` vtable entry stands (upstream's vtable copy
    /// test sets it to a function that always returns false).
    chances_entry: bool,
    pub opens: u32,
    pub absorbs: u32,
    pub proposed_absorbs: u32,
    pub holds: u32,
    pub helds: u32,
    pub releases: u32,
    pub widest_hold: usize,
    pub rows: u64,
    pub prompt_rows: u64,
    pub live_rows: u64,
    /// A flag the hold sets when the first stream's order is as expected
    /// (drafted_test.zig:33).
    pub observe_first: Option<*mut bool>,
    pub ordered: bool,
    /// The last opened stream's first absorbed row (drafted_test.zig:35).
    pub first_start: Option<u64>,
}

impl Default for FakeDrafter {
    fn default() -> Self {
        FakeDrafter {
            lanes: HashMap::new(),
            fail: Fail::None,
            facts: Facts {
                depth: 6,
                step_ms: 0.5,
                ..Facts::default()
            },
            chances_entry: false,
            opens: 0,
            absorbs: 0,
            proposed_absorbs: 0,
            holds: 0,
            helds: 0,
            releases: 0,
            widest_hold: 0,
            rows: 0,
            prompt_rows: 0,
            live_rows: 0,
            observe_first: None,
            ordered: true,
            first_start: None,
        }
    }
}

impl FakeDrafter {
    /// A fake with one failure knob set (drafted_test.zig:21).
    #[must_use]
    pub fn with_fail(fail: Fail) -> FakeDrafter {
        FakeDrafter {
            fail,
            ..FakeDrafter::default()
        }
    }

    /// A fake drafter carrying the given facts (the shared-head-cost and
    /// shared-draft walks construct one with family facts).
    #[must_use]
    pub fn with_facts(facts: Facts<'static>) -> FakeDrafter {
        FakeDrafter {
            facts,
            ..FakeDrafter::default()
        }
    }

    /// The drafter's facts, mutable for tests that change a family fact after
    /// the wrapper was built (upstream writes `head.facts_.tree_nodes`).
    pub fn facts_mut(&mut self) -> &mut Facts<'static> {
        &mut self.facts
    }

    /// The drafter's facts with the static lifetime `with_facts` takes.
    #[must_use]
    pub fn facts_static(&self) -> Facts<'static> {
        self.facts
    }

    /// Give the drafter a `chances` vtable entry (which still returns false,
    /// as the vtable-tweak walk sets it).
    pub fn set_chances_entry(&mut self, on: bool) {
        self.chances_entry = on;
    }
}

fn injected(name: &str) -> Error {
    Error::Backend(name.to_owned())
}

impl Drafter for FakeDrafter {
    fn taps(&self) -> &[u32] {
        &TAPS
    }

    fn facts(&self) -> Facts<'_> {
        self.facts
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.opens += 1;
        if self.fail == Fail::Open {
            return Err(injected("Injected"));
        }
        if self.lanes.contains_key(&(s as usize)) {
            return Err(injected("OpenedTwice"));
        }
        self.lanes.insert(s as usize, Lane::default());
        self.first_start = None;
        Ok(())
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.absorbs += 1;
        if self.fail == Fail::Absorb {
            return Err(injected("Injected"));
        }
        for it in items {
            if it.propose {
                self.proposed_absorbs += 1;
            }
            let l = self
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            let f = it.features;
            if f.space != Space::Host
                || f.dtype != Dtype::U32
                || f.row_bytes != 4
                || it.follow.len() != f.rows as usize
                || f.ready.is_some()
            {
                return Err(injected("Shape"));
            }
            // SAFETY: the feature view is the target's live mapped rows, as
            // Features promises.
            let rows: &[u32] = unsafe {
                std::slice::from_raw_parts((f.buffer + f.offset) as *const u32, f.rows as usize)
            };
            if self.first_start.is_none() {
                self.first_start = Some(it.start);
            }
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
            self.rows += u64::from(f.rows);
            if it.prompt {
                self.prompt_rows += u64::from(f.rows);
            } else {
                self.live_rows += u64::from(f.rows);
            }
        }
        Ok(())
    }

    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        if let Some(seen) = self.observe_first {
            // SAFETY: the caller keeps the flag alive for the walk.
            let seen = unsafe { *seen };
            // SAFETY: the hold's stream is live under the crate's invariants.
            let first = unsafe { &*items[0].stream }.emitted().len() == 1;
            self.ordered = seen && first;
        }
        self.holds += 1;
        self.widest_hold = self.widest_hold.max(items.len());
        for it in items {
            let l = self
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
        self.helds += 1;
        for (s, o) in streams.iter().zip(out.iter_mut()) {
            let l = self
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
        self.releases += 1;
        self.lanes.remove(&(s as usize));
    }

    fn has_chances(&self) -> bool {
        self.chances_entry
    }
}

/// The fake target holding features as `Features` promises (a keep overwrites
/// what it drops), refusing anything else (drafted_test.zig:144 Strict).
pub struct Strict {
    inner: Box<dyn DrafterBackend>,
    snaps: HashMap<usize, Snap>,
    /// Feature reads outside the valid rows.
    pub refused: u32,
    taps: [u32; 8],
    tap_count: usize,
}

/// One stream's held rows: where they start, the rows, and how many are valid.
#[derive(Default)]
struct Snap {
    start: u64,
    rows: Vec<u32>,
    valid: usize,
}

/// A row a keep dropped.
const POISON: u32 = 0xdead;

impl Default for Strict {
    fn default() -> Self {
        Strict {
            inner: Box::new(tensorfold_lanes::fake::Fake::new()),
            snaps: HashMap::new(),
            refused: 0,
            taps: [0; 8],
            tap_count: 0,
        }
    }
}

impl Strict {
    /// A strict target over a fresh fake.
    #[must_use]
    pub fn new() -> Strict {
        Strict::default()
    }

    /// A strict target over any backend (upstream `Strict.inner` is a
    /// `Backend` value; tests wrap a counting backend).
    #[must_use]
    pub fn with_inner(inner: Box<dyn DrafterBackend>) -> Strict {
        Strict {
            inner,
            ..Strict::default()
        }
    }

    fn snap(&mut self, s: *mut Stream<'_>) -> &mut Snap {
        self.snaps.entry(s as usize).or_default()
    }
}

impl DrafterBackend for Strict {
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
            self.refused += 1;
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

/// A twenty-token prompt the walks share (drafted_test.zig:342).
pub const LONG: &[u32] = &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4];

/// The wrapper over the strict target, streaming [`LONG`] restored whole from
/// a kept state: the head has no row yet (drafted_test.zig:475 Restored).
pub struct Restored {
    pub wrapped: Drafted<'static>,
    pub s: Box<Stream<'static>>,
    /// The head's counters, shared with the wrapper's drafter.
    pub head: std::rc::Rc<std::cell::RefCell<FakeDrafter>>,
}

impl Restored {
    /// Opens the target, saves the whole prompt, and streams it restored.
    ///
    /// # Panics
    /// The fake target's refusal.
    #[must_use]
    pub fn new() -> Restored {
        let mut target = Fake::new();
        let mut early = Stream::init(Spec::new("early", LONG, 1));
        target.prefill(&mut early).unwrap();
        // SAFETY: the early stream is live and owned here; the saved state is
        // left to the test's end, as tests may.
        let saved = unsafe { target.save_for_test(&mut early, LONG.len() as u32) }.unwrap();
        target.release(&mut early);
        let strict = Strict {
            inner: Box::new(target),
            ..Strict::new()
        };
        let head = std::rc::Rc::new(std::cell::RefCell::new(FakeDrafter::default()));
        let mut wrapped = Drafted::init(Box::new(strict), Box::new(Shared(head.clone()))).unwrap();
        // boxed before the prefill: the fake keys its lanes by the stream's
        // address, which a move would change
        let mut s = Box::new(Stream::init(Spec {
            reuse: Reuse {
                saved: saved as *mut core::ffi::c_void,
                at: LONG.len() as u32,
                ..Reuse::default()
            },
            ..Spec::new("s", LONG, 32)
        }));
        wrapped.prefill(&mut *s).unwrap();
        Restored { wrapped, s, head }
    }
}

/// The run mode (drafted_test.zig:259).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Plain,
    Wrapped,
    #[expect(dead_code, reason = "the early-first walks are still coming")]
    WrappedEarly,
}

/// One run's case (drafted_test.zig:260).
#[derive(Clone, Copy)]
pub struct Case<'a> {
    #[expect(dead_code, reason = "the root-copy walks are still coming")]
    pub root_copies: bool,
    pub prompt: &'a [u32],
    pub max_new: u32,
    pub sampling: Option<Sampling>,
    pub drafts: bool,
    pub restored: u32,
    pub grammar: Option<*mut Constraint>,
}

impl Default for Case<'_> {
    fn default() -> Self {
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
pub struct Out {
    pub tokens: Vec<Vec<u32>>,
    pub drafted: u64,
    pub accepted: u64,
    #[expect(dead_code, reason = "the restore walks read it next")]
    pub cached: u32,
    pub head: std::rc::Rc<std::cell::RefCell<FakeDrafter>>,
    #[expect(dead_code, reason = "the round-count walks are still coming")]
    pub rounds: u64,
}

/// `Facts.lazy_rows` of a run's drafter (drafted_lazy_test sets it)
/// (drafted_test.zig:286).
pub static LAZY_ROWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The model the driver starts from (drafted_test.zig:270).
#[must_use]
pub fn base() -> tensorfold_lanes::config::Model<'static> {
    static COSTS: std::sync::LazyLock<Vec<tensorfold_lanes::config::Cost>> =
        std::sync::LazyLock::new(|| {
            (1..=16)
                .map(|w| tensorfold_lanes::config::Cost {
                    width: w,
                    ms: 5.0 + 0.8 * f64::from(w),
                })
                .collect()
        });
    tensorfold_lanes::config::Model {
        exact_width: 16,
        gpu_tokens: true,
        window_costs: COSTS.as_slice(),
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 8,
        ..tensorfold_lanes::config::Model::default()
    }
}

/// The drafter handle the walk keeps beside the wrapper's
/// (drafted_test.zig:286): shared state is `Rc<RefCell<_>>` where upstream
/// keeps a pointer.
#[derive(Clone)]
pub struct Shared(std::rc::Rc<std::cell::RefCell<FakeDrafter>>);

impl Shared {
    /// A shared handle over a fresh drafter.
    #[must_use]
    pub fn new(drafter: FakeDrafter) -> Shared {
        Shared(std::rc::Rc::new(std::cell::RefCell::new(drafter)))
    }

    /// The shared cell, for tests that read or change the drafter's facts and
    /// counters.
    #[must_use]
    pub fn inner(&self) -> std::rc::Rc<std::cell::RefCell<FakeDrafter>> {
        self.0.clone()
    }
}

impl Drafter for Shared {
    fn taps(&self) -> &[u32] {
        &TAPS
    }

    fn facts(&self) -> Facts<'_> {
        let inner = self.0.borrow();
        let f = inner.facts();
        // the slice fields are the walk's defaults; the scalars are copied
        Facts {
            draft_kv: f.draft_kv,
            fixed_block: f.fixed_block,
            limit_shared_drafts: f.limit_shared_drafts,
            depth: f.depth,
            step_ms: f.step_ms,
            prior: &[],
            plain_guard: f.plain_guard,
            batched: f.batched,
            shared_heads: f.shared_heads,
            stream_bytes: f.stream_bytes,
            trees: f.trees,
            window_costs: &[],
            lane_costs: &[],
            copy_match: f.copy_match,
            tree_nodes: f.tree_nodes,
            shared_cap: f.shared_cap,
            chances: f.chances,
            confidence_floor: f.confidence_floor,
            slack: f.slack,
            copy_first: f.copy_first,
            hold_costs: &[],
            lazy_rows: f.lazy_rows,
            prompt_reach: f.prompt_reach,
            absorb_ms: f.absorb_ms,
            prefill_warm_last_row: f.prefill_warm_last_row,
        }
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.0.borrow_mut().open(s)
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.0.borrow_mut().absorb(items)
    }

    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.0.borrow_mut().hold_legacy(items)
    }

    fn held(
        &mut self,
        streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        self.0.borrow_mut().held(streams, out)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.0.borrow_mut().release(s);
    }

    fn has_chances(&self) -> bool {
        self.0.borrow().has_chances()
    }

    fn chances(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        self.0.borrow_mut().chances(s, out)
    }
}

/// The engine over either the plain target or the wrapped one.
#[allow(clippy::large_enum_variant)] // Fake carries the test hook slots
enum Under<'a> {
    Plain(Fake),
    Wrapped(Drafted<'a>),
}

impl Under<'_> {
    fn backend<'b>(&'b mut self) -> &'b mut (dyn DrafterBackend + 'b) {
        match self {
            Under::Plain(f) => f,
            Under::Wrapped(d) => d,
        }
    }
}

/// Runs every case to completion in `mode`, returning the tokens and the
/// counters (drafted_test.zig:288 run).
///
/// # Panics
/// Any refusal of the engine, the fake or the drafter.
pub fn run(cases: &[Case<'_>], mode: Mode, batched: bool) -> Out {
    let head = std::rc::Rc::new(std::cell::RefCell::new(FakeDrafter {
        facts: Facts {
            depth: 6,
            step_ms: 0.5,
            batched,
            lazy_rows: LAZY_ROWS.load(std::sync::atomic::Ordering::Relaxed),
            ..Facts::default()
        },
        ..FakeDrafter::default()
    }));
    let mut under: Under<'static> = if mode == Mode::Plain {
        Under::Plain(Fake::new())
    } else {
        let strict = Strict {
            inner: Box::new(Fake::new()),
            ..Strict::new()
        };
        Under::Wrapped(
            Drafted::init(Box::new(strict), Box::new(Shared(head.clone()))).unwrap(),
        )
    };
    let cfg = {
        // the drafter's facts shape the target's for a wrapped run; the
        // borrow ends with the model
        let m = match &under {
            Under::Plain(_) => base(),
            Under::Wrapped(d) => d.facts(base()),
        };
        tensorfold_lanes::config::Config::new(&m, 16, 15).unwrap()
    };
    let mut clock = FixedClock::default();
    let backend = under.backend();
    let mut engine = tensorfold_lanes::engine::Engine::init(&cfg, backend, &mut clock);
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    for c in cases {
        let saved: *mut Vec<u32> = if c.restored > 0 {
            let mut early_target = Fake::new();
            let mut early = Stream::init(Spec::new(
                "early",
                &c.prompt[..c.restored as usize],
                1,
            ));
            early_target.prefill(&mut early).unwrap();
            // SAFETY: the early stream is live and owned here; the state is
            // left to the test's end.
            unsafe { early_target.save_for_test(&mut early, c.restored) }.unwrap()
        } else {
            std::ptr::null_mut()
        };
        let proposer: Option<Box<dyn tensorfold_lanes::proposer::Proposer>> = if c.drafts {
            Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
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
                saved: saved as *mut core::ffi::c_void,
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
    out
}
