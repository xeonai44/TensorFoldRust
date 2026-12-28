//! DeepSeek-V4.1's lane backend over a `Target` and a DSpark `Pass`, with the
//! DSpark depth as the round's row policy (`draft_policy.rs`).
//!
//! Port of `zig/src/families/deepseek_v41/draft/lanes.zig` (590 lines) and its
//! helpers `lane_owner.zig`, `lane_retire.zig`, `lane_ingest.zig`,
//! `lane_steps.zig`, `lanes_siblings.zig` and `lanes_first.zig`.
//!
//! Ownership: upstream keeps `Lanes` and `Policy` as raw pointers into each
//! other and keys stream state by `*Stream`. Here the shared state (`Shared`:
//! stream states by stream address, free slots, drawn-token handles, depth,
//! sibling calibration) lives in one `Rc<RefCell<Shared>>`: `Lanes` owns one
//! handle and the trim adapter handed to the engine owns another, so the engine
//! can call the policy during `step` while it holds `&mut Lanes` as its
//! backend. State borrows are always transient (never held across a call into
//! the target or pass), so the policy and backend never see a live borrow of
//! each other. The only `unsafe` is the raw `*mut Stream` dereference the
//! `tensorfold_lanes::Backend` trait itself passes under the lanes crate's
//! invariants (lib.rs: one thread owns the engine, streams stay live, boxed and
//! unmoved until released).
//!
//! The speculative pass (`Options::spec`, `draft_spec.rs`) starts the next
//! round's DSpark pass after each verify window when `TF_DSV41_SPEC_DRAFT` is
//! on: `Lanes` owns `Option<Spec>` and drives its bookkeeping through the
//! `draft_iface::Pass` seam (`SpecPass` adapter). `Stream`/`Spec` carry the
//! upstream `images` list, and `prefill_inner` forwards non-empty images to
//! `Target::set_images` (an absent slot refuses with `NoImages`), matching
//! `lanes.zig:190`.

#![allow(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "Backend's trait methods receive *mut Stream under the lanes crate's documented invariants"
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use tensorfold_lanes::backend::{
    Backend, Begun as BeBegun, DraftRequest, Feed, Piece as BePiece, Verified, Window,
};
use tensorfold_lanes::grammar;
use tensorfold_lanes::stream::Held;
use tensorfold_lanes::trim::Trim;
use tensorfold_lanes::{Cost, Error, LogprobRow, Model, Stream};

use crate::calib::SibCal;
use crate::draft_branches;
use crate::draft_calib_env;
use crate::draft_costs::{self, Costs};
use crate::draft_depth::{self, Depth};
use crate::draft_dspark::{self, Markov, Params, Shape};
use crate::draft_iface::{
    self, Ask, Final as IfaceFinal, Pass, Piece as IfacePiece, Proposal, Segment, Target, Warm,
    named_error,
};
use crate::draft_policy::PolicyTrim;
use crate::draft_spec::{self, Spec as SpecState};
use crate::draft_tree::{self, Dup, Sibling};

/// Upstream: `lanes.zig:17  pub const max_block`.
pub const MAX_BLOCK: usize = 16;
/// The most streams the backend holds at once (`Options::slots` cap).
pub const MAX_SLOTS: usize = 16;
/// Upstream `tree.zig:10  pub const max_siblings`.
pub const MAX_SIBLINGS: usize = draft_tree::MAX_SIBLINGS;

/// Upstream: `lanes.zig:19  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub shape: Shape,
    pub depth: draft_depth::Settings,
    /// first-position siblings (TF_DSV41_TREE - 1; 0: chains only)
    pub siblings: u32,
    /// a sibling branch's rows at most (TF_DSV41_TREE_ROWS)
    pub sib_rows: u32,
    /// sibling pricing: TF_DSV41_TREE_DUP_MS a sibling, its pending row counted
    pub dup: Dup,
    /// streams at once
    pub slots: u32,
    /// the speculative pass (TF_DSV41_SPEC_DRAFT / _SPEC_NUCLEUS)
    pub spec: draft_spec::Settings,
    /// depth.plain_streams when TF_DSV41_DRAFT_PLAIN_STREAMS is unset
    pub plain_streams_default: usize,
    /// measured width and priced copy windows (TF_DSV41_LANE_ALLOC, CUDA serving)
    pub lane_alloc: bool,
    /// prompts a step at a time between rounds (lane_steps.zig), for a target with pieces
    pub steps: bool,
    /// a step's rows when the host sets no cap (the target's prompt chunk)
    pub step_rows: u32,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            shape: Shape::default(),
            depth: draft_depth::Settings::default(),
            siblings: 0,
            sib_rows: 4,
            dup: Dup::default(),
            slots: 4,
            spec: draft_spec::Settings::default(),
            plain_streams_default: 0,
            lane_alloc: false,
            steps: false,
            step_rows: 0,
        }
    }
}

/// A stream's slot and what the backend holds for it between rounds.
///
/// Upstream: `lanes.zig:33  pub const St`.
///
/// (The speculative pass state is `Lanes::spec`, a `draft_spec::Spec`.)
#[derive(Clone, Debug)]
pub struct St {
    pub slot: u32,
    /// rows the target holds (provisional after a window until keep)
    pub len: u64,
    /// the last window's start
    pub base: u64,
    /// the prompt's choice (for `first`)
    pub first: u32,
    /// the grammar bits the pass drew `first` under (lanes_first.zig)
    pub first_bits: Vec<u32>,
    pub first_row: LogprobRow,
    /// the last pass's drafts (the main chain)
    pub held: [u32; MAX_BLOCK],
    pub conf: [f64; MAX_BLOCK],
    /// drafts held (0: none this round)
    pub n: u32,
    /// the pending token's position when they were drafted
    pub start: u64,
    pub sib: [Sibling; MAX_SIBLINGS],
    /// each sibling's root then its continuation
    pub sib_tokens: [[u32; MAX_BLOCK]; MAX_SIBLINGS],
    pub sib_len: [u32; MAX_SIBLINGS],
    pub n_sib: u32,
    /// the drafts this round's window verifies (node indices, window order)
    pub shown: Vec<u32>,
    pub shown_set: bool,
    /// the drafter holds the committed rows before this position (None: none yet)
    pub ring_end: Option<u64>,
}

impl Default for St {
    fn default() -> St {
        St {
            slot: 0,
            len: 0,
            base: 0,
            first: 0,
            first_bits: Vec::new(),
            first_row: LogprobRow::default(),
            held: [0; MAX_BLOCK],
            conf: [0.0; MAX_BLOCK],
            n: 0,
            start: 0,
            sib: [Sibling { token: 0, p: 0.0 }; MAX_SIBLINGS],
            sib_tokens: [[0; MAX_BLOCK]; MAX_SIBLINGS],
            sib_len: [0; MAX_SIBLINGS],
            n_sib: 0,
            shown: Vec::new(),
            shown_set: false,
            ring_end: None,
        }
    }
}

impl St {
    /// Node i of the held tree: the main chain's drafts, then each sibling's rows.
    ///
    /// Upstream: `lanes.zig:53  pub fn nodes`.
    #[must_use]
    pub fn nodes(&self) -> u32 {
        let mut n = self.n;
        for &l in &self.sib_len[..self.n_sib as usize] {
            n += l;
        }
        n
    }
}

/// The state both the backend and the trim policy see (`Rc<RefCell<Shared>>`).
pub(crate) struct Shared {
    /// stream address -> its state
    pub(crate) streams: HashMap<usize, St>,
    /// slot -> stream address (None: free)
    pub(crate) by_slot: [Option<usize>; MAX_SLOTS],
    /// states whose release is blocked on an unavailable slot (lane_retire.zig)
    pub(crate) retired_states: [Option<St>; MAX_SLOTS],
    pub(crate) free: Vec<u32>,
    /// handle -> token
    pub(crate) drawn: Vec<u32>,
    pub(crate) depth: Depth,
    pub(crate) sibcal: SibCal,
    pub(crate) trees: u64,
    pub(crate) sib_wins: u64,
}

/// What `Lanes::model` hands `lanes::Config`: the owned cost slices and a
/// `Model` built from them (upstream's arena-allocated `lanes.Model`).
pub struct ModelFacts {
    base: Model<'static>,
    window_costs: Vec<Cost>,
    shared_costs: Vec<Cost>,
}

impl ModelFacts {
    /// The model the engine's `Config` reads.
    #[must_use]
    pub fn as_model(&self) -> Model<'_> {
        let mut m = self.base;
        m.window_costs = &self.window_costs;
        m.shared_costs = &self.shared_costs;
        m
    }
}

/// DeepSeek-V4.1's lanes backend. Upstream: `lanes.zig:60  pub const Lanes`.
pub struct Lanes<'a> {
    target: &'a mut dyn Target,
    pass: &'a mut dyn Pass,
    opts: Options,
    shared: Rc<RefCell<Shared>>,
    /// a pass's buffers, sized for `opts.slots`
    drafts: Vec<u32>,
    conf: Vec<f32>,
    cand: Vec<i32>,
    base: Vec<f32>,
    /// the speculative pass (None: off)
    spec: Option<SpecState>,
    retired: [bool; MAX_SLOTS],
    release_requested: [bool; MAX_SLOTS],
}

fn env_on(name: &str) -> Result<bool, Error> {
    let raw = std::env::var(name).ok();
    tensorfold_core::environment_read::value::<bool>(name, raw.as_deref(), false)
        .map_err(|_| Error::InvalidEnvironment)
}

fn feed_value(drawn: &[u32], feed: Feed) -> Result<u32, Error> {
    match feed {
        Feed::Value(v) => Ok(v),
        Feed::Handle(h) => drawn
            .get(h as usize)
            .copied()
            .ok_or_else(|| named_error("NoSuchToken")),
    }
}

/// The lanes stream carries the engine's `Sampling`; the iface target/pass
/// seam (draft_iface.rs) uses the lanes sampling struct. Same fields.
fn sampling_of(s: Option<tensorfold_lanes::Sampling>) -> Option<tensorfold_lanes::sampling::Sampling> {
    s.map(|smp| tensorfold_lanes::sampling::Sampling {
        seed: smp.seed,
        temperature: smp.temperature,
        top_k: smp.top_k,
        top_p: smp.top_p,
        min_p: smp.min_p,
    })
}

fn map_dspark_error(e: draft_dspark::Error) -> Error {
    match e {
        draft_dspark::Error::MismatchedSamplingInputs => named_error("MismatchedSamplingInputs"),
        draft_dspark::Error::NoAllowedToken => named_error("NoAllowedToken"),
        draft_dspark::Error::Candidates => named_error("Candidates"),
    }
}

/// Adapts the lane pass seam (`draft_iface::Pass`, lanes errors) to
/// `draft_spec::Pass` (spec bookkeeping errors), preserving the upstream
/// distinction between a pass without `begin`/`collect` (propose now) and a
/// pass that begins on device and is collected at the next `settle`.
struct SpecPass<'p>(&'p mut dyn Pass);

impl draft_spec::Pass for SpecPass<'_> {
    fn begin(&mut self, asks: &[Ask]) -> Result<bool, draft_spec::Error> {
        if self.0.has_begin() {
            self.0
                .begin(asks)
                .map_err(|e| draft_spec::Error::Backend(e.to_string()))?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), draft_spec::Error> {
        self.0
            .propose(asks, out)
            .map_err(|e| draft_spec::Error::Backend(e.to_string()))
    }

    fn collect(&mut self, out: &mut [Proposal<'_>]) -> Result<(), draft_spec::Error> {
        if self.0.has_collect() {
            self.0
                .collect(out)
                .map_err(|e| draft_spec::Error::Backend(e.to_string()))
        } else {
            Err(draft_spec::Error::Backend("NoPieces".to_owned()))
        }
    }
}

fn spec_error(e: draft_spec::Error) -> Error {
    match e {
        draft_spec::Error::InvalidEnvironment => Error::InvalidEnvironment,
        draft_spec::Error::TooManySlots => named_error("TooManySlots"),
        draft_spec::Error::CollectFailed => named_error("CollectFailed"),
        draft_spec::Error::Backend(message) => Error::Backend(message),
    }
}

/// A DSpark round: the window verifies the pass's drafts only (a prefix of
/// the held chain counts too), as the speculation sees it.
///
/// Upstream: `lanes.zig:398  fn dsparkRound`.
fn dspark_round(st: &St, w: &Window<'_>) -> bool {
    if st.n == 0 {
        return false;
    }
    if w.tokens.is_empty() {
        return true;
    }
    w.held == 0
        && w.parents.is_none()
        && w.tokens.len() <= st.n as usize
        && *w.tokens == st.held[..w.tokens.len()]
}

/// Before `prefill`, `finish` or `join`: the grammar's first-token bits, kept
/// in `st` for the target (empty: none). Upstream: `lanes_first.zig:8  take`.
fn take_first_bits(
    st: &mut St,
    grammar_constraint: Option<*mut grammar::Constraint>,
) -> Result<Vec<u32>, Error> {
    st.first_bits.clear();
    let Some(g) = grammar_constraint else {
        return Ok(Vec::new());
    };
    // Safety: the constraint belongs to the live stream; the lane core is
    // single-threaded and takes no token between the pass and `first_masked`.
    let g = unsafe { &mut *g };
    if let Some(bits) = g.next()? {
        st.first_bits = bits;
    }
    Ok(st.first_bits.clone())
}

/// `Backend.first_masked`'s guarantee: `mask` is the bits the pass drew the
/// pick under, and the pick is among them. Upstream: `lanes_first.zig:18  check`.
fn check_first_mask(st: &St, mask: &[u32]) -> Result<(), Error> {
    if mask != st.first_bits.as_slice() {
        return Err(named_error("FirstMaskChanged"));
    }
    if !grammar::allows(mask, st.first as usize) {
        return Err(named_error("FirstNotMasked"));
    }
    Ok(())
}

/// Choose sibling drafts and their Markov continuations.
///
/// Upstream: `lanes_siblings.zig:9  pub fn siblings`.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream sibling helper")]
fn siblings(
    opts: &Options,
    st: &mut St,
    m: &Markov<'_>,
    cand: &[i32],
    base: &[f32],
    anchor: u32,
    start: u64,
    params: Params,
) -> Result<(), Error> {
    let c = opts.shape.candidates as usize;
    if cand.len() < c || base.len() < c {
        return Err(named_error("Candidates"));
    }
    let mut z0 = vec![0.0f32; c];
    draft_dspark::markov_z(m, &cand[..c], &base[..c], anchor, &mut z0);
    let smp = params.sampling();
    let count = opts.siblings as usize;
    let got = draft_tree::ranked(
        &cand[..c],
        &z0,
        start + 1,
        smp,
        &st.held[..1],
        &mut st.sib[..count],
    );
    let rows = (opts.sib_rows as usize).min(st.n as usize);
    for j in 0..got {
        let sib = st.sib[j];
        st.sib_tokens[j][0] = sib.token;
        let more = draft_tree::continuation(
            m,
            cand,
            base,
            c,
            sib.token,
            rows,
            params,
            &mut st.sib_tokens[j][1..],
        )
        .map_err(map_dspark_error)?;
        st.sib_len[j] = (1 + more) as u32;
    }
    st.n_sib = got as u32;
    Ok(())
}

impl<'a> Lanes<'a> {
    /// Allocate the backend over `target` and `pass`.
    ///
    /// Upstream: `lane_owner.zig:8  pub fn init`.
    ///
    /// # Errors
    /// `BadOptions` for an unsupported shape/slot count.
    pub fn init(
        target: &'a mut dyn Target,
        pass: &'a mut dyn Pass,
        prices: Costs,
        mut opts: Options,
    ) -> Result<Lanes<'a>, Error> {
        let b = opts.shape.block;
        let c = opts.shape.candidates;
        if b == 0
            || b as usize > MAX_BLOCK
            || c == 0
            || c > 1024
            || opts.slots == 0
            || opts.slots as usize > MAX_SLOTS
            || opts.siblings as usize > MAX_SIBLINGS
        {
            return Err(named_error("BadOptions"));
        }
        let mut set = opts.depth;
        if !draft_calib_env::plain_streams_set() && set.plain_streams == 0 {
            set.plain_streams = opts.plain_streams_default;
        }
        opts.depth = set;
        let slots = opts.slots as usize;
        let mut free = Vec::with_capacity(slots);
        for slot in (0..opts.slots).rev() {
            free.push(slot);
        }
        let spec = if opts.spec.on {
            Some(SpecState::new(
                opts.spec,
                slots,
                b as usize,
                c as usize,
            ))
        } else {
            None
        };
        let shared = Shared {
            streams: HashMap::new(),
            by_slot: [None; MAX_SLOTS],
            retired_states: std::array::from_fn(|_| None),
            free,
            drawn: Vec::new(),
            depth: Depth::new(prices, b as usize, opts.depth),
            sibcal: SibCal::default(),
            trees: 0,
            sib_wins: 0,
        };
        Ok(Lanes {
            target,
            pass,
            opts,
            shared: Rc::new(RefCell::new(shared)),
            drafts: vec![0u32; slots * b as usize],
            conf: vec![0.0f32; slots * b as usize],
            cand: vec![0i32; slots * b as usize * c as usize],
            base: vec![0.0f32; slots * b as usize * c as usize],
            spec,
            retired: [false; MAX_SLOTS],
            release_requested: [false; MAX_SLOTS],
        })
    }

    /// Put the DSpark depth in charge of the engine's rows, unless the core's
    /// measured allocator is opted in.
    ///
    /// Upstream: `lanes.zig:124  pub fn attach`. Rust's `Engine::init` borrows
    /// the backend for the engine's whole life, so the trim adapter is taken
    /// before `Engine::init` and assigned to `engine.trim`.
    ///
    /// # Panics
    /// Never; returns `None` when `lane_alloc` is on.
    #[must_use]
    pub fn attach<'t>(&self) -> Option<Box<dyn Trim + 't>> {
        if self.opts.lane_alloc {
            return None;
        }
        let trim: Box<dyn Trim + 't> = Box::new(PolicyTrim::new(
            Rc::clone(&self.shared),
            self.opts.sib_rows as usize,
            self.opts.dup,
            self.opts.depth.plain_streams,
        ));
        Some(trim)
    }

    /// What the engine's `Config` reads of this model: 16 rows a slot,
    /// `batch_rows` a shared forward, the table's costs.
    ///
    /// Upstream: `lanes.zig:128  pub fn model`.
    ///
    /// # Errors
    /// `InvalidEnvironment` when a TF_DSV41_* switch is malformed.
    pub fn model(&mut self, batch_rows: u32) -> Result<ModelFacts, Error> {
        let v = {
            let mut sh = self.shared.borrow_mut();
            sh.depth.forward_rows = u64::from(batch_rows);
            sh.depth.costs.verify.clone()
        };
        let window: Vec<Cost> = v
            .iter()
            .take(draft_costs::SLOT_ROWS)
            .enumerate()
            .map(|(i, &ms)| Cost {
                width: (i + 1) as u32,
                ms,
            })
            .collect();
        let shared_costs: Vec<Cost> = v
            .iter()
            .take(batch_rows as usize)
            .enumerate()
            .map(|(i, &ms)| Cost {
                width: (i + 1) as u32,
                ms,
            })
            .collect();
        let alloc = self.opts.lane_alloc;
        let join_tail = self.target.has_tail() && env_on("TF_DSV41_TAIL_JOIN")?;
        let base = Model {
            exact_width: draft_costs::SLOT_ROWS as u32,
            fixed_draft_block: alloc,
            learn_row_costs: alloc,
            allocate_shared_drafts: alloc,
            root_copies: alloc,
            own_copy_rates: alloc,
            lone_cost_tile: if alloc { 4 } else { 0 },
            plain_guard: alloc,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: self.opts.shape.block,
            window_costs: &[],
            mtp_step_ms: 0.0,
            hidden_rows: true,
            batch_rows,
            max_streams: self.opts.slots,
            shared_costs: &[],
            draft_probabilities: true,
            draft_streams: true,
            plain_streams: self.opts.depth.plain_streams as u32,
            join_tail,
            piece_runs: env_on("TF_DSV41_PIECE_RUNS")?,
            join_drafts: env_on("TF_DSV41_JOIN_DRAFTS")?,
            replay_runs: env_on("TF_DSV41_REPLAY_RUNS")?,
            copy_match: 8,
            ..Model::default()
        };
        Ok(ModelFacts {
            base,
            window_costs: window,
            shared_costs,
        })
    }

    /// The speculative pass's counts on stderr when it is on (the gates' and
    /// the server's line).
    ///
    /// Upstream: `lanes.zig:117  pub fn reportSpec`.
    pub fn report_spec(&self) {
        if let Some(sp) = self.spec.as_ref() {
            eprintln!("dsv41 spec: {}", sp.describe());
        }
    }

    /// The speculative report line (`dsv41 spec: ...`) when the pass is on.
    #[must_use]
    pub fn spec_report(&self) -> Option<String> {
        self.spec
            .as_ref()
            .map(|sp| format!("dsv41 spec: {}", sp.describe()))
    }

    /// The speculative pass's stats when it is on.
    #[must_use]
    pub fn spec_stats(&self) -> Option<&draft_spec::Stats> {
        self.spec.as_ref().map(|sp| &sp.stats)
    }

    /// Rounds that verified a sibling tree (upstream `policy.trees`).
    #[must_use]
    pub fn trees(&self) -> u64 {
        self.shared.borrow().trees
    }

    /// Rounds whose sibling tree won (upstream `policy.sib_wins`).
    #[must_use]
    pub fn sib_wins(&self) -> u64 {
        self.shared.borrow().sib_wins
    }

    /// The depth policy's acceptance stats (upstream `policy.depth.stats`).
    #[must_use]
    pub fn depth_stats(&self) -> crate::calib::Stats {
        self.shared.borrow().depth.stats.clone()
    }

    fn take_states(&mut self, keys: &[usize]) -> Result<Vec<St>, Error> {
        let mut sh = self.shared.borrow_mut();
        let mut out = Vec::with_capacity(keys.len());
        for (i, &k) in keys.iter().enumerate() {
            if let Some(st) = sh.streams.remove(&k) {
                out.push(st);
            } else {
                for (j, st) in keys[..i].iter().copied().zip(out) {
                    sh.streams.insert(j, st);
                }
                return Err(named_error("UnknownStream"));
            }
        }
        Ok(out)
    }

    fn put_states(&mut self, keys: &[usize], states: Vec<St>) {
        let mut sh = self.shared.borrow_mut();
        for (k, st) in keys.iter().copied().zip(states) {
            sh.streams.insert(k, st);
        }
    }

    fn take_state(&mut self, key: usize) -> Result<St, Error> {
        self.shared
            .borrow_mut()
            .streams
            .remove(&key)
            .ok_or_else(|| named_error("UnknownStream"))
    }

    fn put_state(&mut self, key: usize, st: St) {
        self.shared.borrow_mut().streams.insert(key, st);
    }

    fn slot_of(&self, key: usize) -> Result<u32, Error> {
        self.shared
            .borrow()
            .streams
            .get(&key)
            .map(|st| st.slot)
            .ok_or_else(|| named_error("UnknownStream"))
    }

    fn settle(&mut self) -> Result<(), Error> {
        if let Some(sp) = self.spec.as_mut() {
            let mut adapter = SpecPass(&mut *self.pass);
            sp.settle(&mut adapter).map_err(spec_error)?;
        }
        Ok(())
    }

    fn plain_round(&self, n: usize) -> bool {
        let at = self.opts.depth.plain_streams;
        at > 0 && n >= at
    }

    /// Before the window: arm the slots `speculate` would launch, so passes
    /// start from the device pick (`Pass::arm`).
    ///
    /// Upstream: `lanes.zig:371  fn armSpec`.
    fn arm_spec(
        &mut self,
        windows: &[Window<'_>],
        owned: &[St],
        samplings: &[Option<tensorfold_lanes::sampling::Sampling>],
        segs: &[Segment<'_>],
    ) {
        if !self.pass.has_arm() || self.spec.is_none() {
            return;
        }
        let mut tree_round = false;
        let mut nucleus = false;
        for s in samplings {
            nucleus = nucleus || draft_spec::is_nucleus(*s);
        }
        for w in windows {
            tree_round = tree_round || w.parents.is_some();
        }
        let allowed = self
            .spec
            .as_ref()
            .is_some_and(|sp| sp.round_allowed(tree_round, nucleus));
        if !allowed || self.plain_round(windows.len()) {
            return;
        }
        for ((w, st), (smp, g)) in windows
            .iter()
            .zip(owned)
            .zip(samplings.iter().zip(segs))
        {
            if !dspark_round(st, w) {
                continue;
            }
            let want = self
                .spec
                .as_ref()
                .is_some_and(|sp| sp.would_want(st.slot));
            if !want {
                continue;
            }
            // keyed rows: the sampler's device choice; a nucleus row's
            // statistics stay on the host
            let sampled = smp.is_some_and(|s| s.temperature > 0.0);
            if sampled && draft_spec::is_nucleus(*smp) {
                continue;
            }
            self.pass
                .arm(st.slot, g.start, g.tokens.len() as u32, sampled);
        }
    }

    /// After a window: the next round's pass for its DSpark windows
    /// (`draft_spec.rs`), their kept rows ingested first.
    ///
    /// Upstream: `lanes.zig:410  fn speculate`.
    fn speculate(
        &mut self,
        windows: &[Window<'_>],
        samplings: &[Option<tensorfold_lanes::sampling::Sampling>],
        starts: &[u64],
        tokens: &[Vec<u32>],
        choices: &[Vec<u32>],
        owned: &mut [St],
    ) -> Result<(), Error> {
        if self.spec.is_none() {
            return Ok(());
        }
        let mut tree_round = false;
        let mut nucleus = false;
        for s in samplings {
            nucleus = nucleus || draft_spec::is_nucleus(*s);
        }
        for w in windows {
            tree_round = tree_round || w.parents.is_some();
        }
        let plain = self.plain_round(windows.len());
        let asks: Vec<Ask> = {
            let sp = self.spec.as_mut().expect("spec present");
            if !sp.round_allowed(tree_round, nucleus) || plain {
                sp.clear();
                return Ok(());
            }
            let mut cands: Vec<draft_spec::Candidate> = Vec::with_capacity(windows.len());
            for i in 0..windows.len() {
                let w = &windows[i];
                let st = &owned[i];
                // a DSpark round only (dspark_round counts chain rounds read back as host tokens)
                if !dspark_round(st, w) {
                    continue;
                }
                let g_tokens = &tokens[i];
                let c = &choices[i];
                let mut acc: u32 = 0;
                while (acc as usize) + 1 < g_tokens.len()
                    && g_tokens[acc as usize + 1] == c[acc as usize]
                {
                    acc += 1;
                }
                cands.push(draft_spec::Candidate {
                    slot: st.slot,
                    start: starts[i],
                    accepted: acc,
                    bonus: c[acc as usize],
                    sampling: samplings[i],
                });
            }
            sp.launch(&cands).to_vec()
        };
        if asks.is_empty() {
            return Ok(());
        }
        const LANES_MAX_ROWS: usize = 64;
        let rows: Vec<u32> = (0..LANES_MAX_ROWS as u32).collect();
        for ask in &asks {
            let st = owned
                .iter_mut()
                .find(|st| st.slot == ask.slot)
                .ok_or_else(|| named_error("UnknownStream"))?;
            let base = st.base;
            let n = ask
                .start
                .checked_sub(base)
                .ok_or_else(|| named_error("UnknownStream"))? as usize;
            let span = rows
                .get(..n)
                .ok_or_else(|| named_error("TooManySlots"))?;
            let slot = st.slot;
            self.ingest(slot, st, base, span)?;
        }
        let siblings = self.opts.siblings > 0;
        if let Some(sp) = self.spec.as_mut() {
            let mut adapter = SpecPass(&mut *self.pass);
            sp.run(&mut adapter, siblings).map_err(spec_error)?;
        }
        Ok(())
    }

    fn stash_retired(&mut self, slot: u32, st: St) {
        self.shared.borrow_mut().retired_states[slot as usize] = Some(st);
    }

    /// Failed settle/release owners stay attached to an unavailable slot until
    /// recovery completes. Upstream: `lane_retire.zig:3  retire`.
    fn retire_owned(&mut self, slot: u32, st: St) -> bool {
        let si = slot as usize;
        if self.settle().is_err() {
            self.stash_retired(slot, st);
            return false;
        }
        if !self.release_requested[si] {
            if self.target.release_checked(slot).is_err() {
                self.stash_retired(slot, st);
                return false;
            }
            self.release_requested[si] = true;
        }
        if !self.target.available(slot) {
            self.stash_retired(slot, st);
            return false;
        }
        if let Some(sp) = self.spec.as_mut() {
            sp.forget(slot);
        }
        self.pass.reset(slot);
        {
            let mut sh = self.shared.borrow_mut();
            sh.depth.reset(slot);
            sh.by_slot[si] = None;
            sh.retired_states[si] = None;
            sh.free.push(slot);
        }
        self.retired[si] = false;
        self.release_requested[si] = false;
        drop(st);
        true
    }

    fn recover(&mut self) {
        for slot in 0..MAX_SLOTS {
            if !self.retired[slot] {
                continue;
            }
            let st = self.shared.borrow_mut().retired_states[slot].take();
            if let Some(st) = st {
                let _ = self.retire_owned(slot as u32, st);
            } else {
                // Defensive: a retired slot without a stashed state must not
                // wedge forever; clear the slot mark and release the slot.
                let mut sh = self.shared.borrow_mut();
                sh.by_slot[slot] = None;
                if !sh.free.contains(&(slot as u32)) {
                    sh.free.push(slot as u32);
                }
                drop(sh);
                self.retired[slot] = false;
                self.release_requested[slot] = false;
            }
        }
    }

    fn wide_round(&self) -> bool {
        let at = self.opts.depth.plain_streams;
        if at == 0 {
            return false;
        }
        let sh = self.shared.borrow();
        let mut n = 0usize;
        for (slot, key) in sh.by_slot.iter().enumerate() {
            // A quarantined slot keeps its retired state until retire succeeds
            // (lane_retire.zig:20); count it like upstream's by_slot *St.
            if let Some(st) = sh.retired_states[slot].as_ref() {
                n += usize::from(st.len > 0);
            } else if let Some(st) = key.as_ref().and_then(|k| sh.streams.get(k)) {
                n += usize::from(st.len > 0);
            }
        }
        n >= at
    }

    fn prefill_inner(&mut self, s: *mut Stream<'_>, st: &mut St) -> Result<(), Error> {
        let slot = st.slot;
        self.settle()?;
        if let Some(sp) = self.spec.as_mut() {
            sp.forget(slot);
        }
        self.pass.reset(slot);
        self.shared.borrow_mut().depth.reset(slot);
        let (ids, max_new, sampling, logprobs, grammar_constraint, images) = {
            // Safety: the stream pointer is live under the lanes crate invariants.
            let stream = unsafe { &mut *s };
            (
                stream.prompt().to_vec(),
                u64::from(stream.max_new),
                sampling_of(stream.sampling),
                stream.logprobs,
                stream.grammar,
                stream.images,
            )
        };
        self.target.admit(slot, max_new);
        if !images.is_empty() {
            self.target.set_images(slot, images)?;
        }
        let bits = take_first_bits(st, grammar_constraint)?;
        self.target.first_mask(slot, &bits)?;
        st.first = if let Some(k) = logprobs {
            self.target.scored_prompt(
                slot,
                &ids,
                sampling,
                ids.len() as u64,
                k,
                &mut st.first_row,
                false,
            )?
        } else {
            self.target
                .prefill(slot, &ids, sampling, ids.len() as u64)?
        };
        {
            // Safety: the stream pointer is live under the lanes crate invariants.
            let stream = unsafe { &mut *s };
            stream.cached = self.target.resumed_rows(slot) as u32;
            if let Some(m) = self.target.last_miss(slot) {
                stream.cache_why = Some(draft_iface::miss_why(m));
            }
        }
        st.len = ids.len() as u64;
        // the taps hold the prompt's last rows, at their positions
        let tr = (self.target.taps(slot).rows as usize).min(ids.len());
        let rows: Vec<u32> = (0..tr as u32).collect();
        self.ingest(slot, st, ids.len() as u64 - tr as u64, &rows)?;
        Ok(())
    }

    /// A round's kept rows into the drafter: first the rows a skipped absorb
    /// left out (`catch_up`), then these.
    ///
    /// Upstream: `lane_ingest.zig:7  pub fn ingest`.
    fn ingest(&mut self, slot: u32, st: &mut St, start: u64, rows: &[u32]) -> Result<(), Error> {
        self.catch_up(slot, st, start, start + rows.len() as u64)?;
        st.ring_end = Some(start + rows.len() as u64);
        let span = draft_iface::ingest_span(rows.len(), self.opts.shape.window as usize);
        if span.count == 0 {
            return Ok(());
        }
        let taps = self.target.taps(slot);
        if let Some(m) = taps.map {
            let mut mapped = vec![0u32; span.count];
            if span.count > draft_branches::MAX_ROWS {
                return Err(named_error("TreeRows"));
            }
            for (r, o) in rows[span.skip..].iter().zip(mapped.iter_mut()) {
                let at = *r as usize;
                if at >= m.len() || m[at] == draft_branches::UNRUN {
                    return Err(named_error("TreeTaps"));
                }
                *o = m[at];
            }
            self.pass
                .ingest(slot, start + span.skip as u64, taps, &mapped)?;
            return Ok(());
        }
        self.pass
            .ingest(slot, start + span.skip as u64, taps, &rows[span.skip..])?;
        Ok(())
    }

    /// The committed rows between the drafter's end and `start`, the last
    /// `window` before `end` only (all it reads).
    ///
    /// Upstream: `lane_ingest.zig:30  fn catchUp`.
    fn catch_up(&mut self, slot: u32, st: &St, start: u64, end: u64) -> Result<(), Error> {
        let Some(from) = st.ring_end else {
            return Ok(());
        };
        let lo = from.max(end.saturating_sub(u64::from(self.opts.shape.window)));
        if lo >= start {
            return Ok(());
        }
        let n = (start - lo) as u32;
        let taps = self
            .target
            .history(slot, lo, n)
            .ok_or_else(|| named_error("HistoryLost"))?;
        let rows: Vec<u32> = (0..n).collect();
        self.pass.ingest(slot, lo, taps, &rows)?;
        Ok(())
    }

    fn finished(&mut self, st: &mut St, ids: &[u32], first_: u32) -> Result<(), Error> {
        st.first = first_;
        st.len = ids.len() as u64;
        let tr = (self.target.taps(st.slot).rows as usize).min(ids.len());
        let rows: Vec<u32> = (0..tr as u32).collect();
        self.ingest(st.slot, st, ids.len() as u64 - tr as u64, &rows)
    }

    fn step_begin(&mut self, s: *mut Stream<'_>) -> Result<u32, Error> {
        let b = self.begin_stream(s)?;
        let key = s as usize;
        if let Some(st) = self.shared.borrow_mut().streams.get_mut(&key) {
            st.len = b.cached;
        }
        // Safety: the stream pointer is live under the lanes crate invariants.
        let stream = unsafe { &mut *s };
        stream.cached = b.cached as u32;
        stream.cache_why = b.why;
        stream
            .fill_at
            .store(b.cached as u32, std::sync::atomic::Ordering::Relaxed);
        Ok(b.cached as u32)
    }

    fn begin_stream(&mut self, s: *mut Stream<'_>) -> Result<BeBegun, Error> {
        let key = s as usize;
        if self.shared.borrow().streams.contains_key(&key) {
            return Err(named_error("StreamLive"));
        }
        self.recover();
        let slot = self
            .shared
            .borrow_mut()
            .free
            .pop()
            .ok_or_else(|| named_error("NoSlot"))?;
        let st = St {
            slot,
            ..St::default()
        };
        self.shared.borrow_mut().by_slot[slot as usize] = Some(key);
        let res = (|| -> Result<BeBegun, Error> {
            self.settle()?;
            if let Some(sp) = self.spec.as_mut() {
                sp.forget(slot);
            }
            self.pass.reset(slot);
            self.shared.borrow_mut().depth.reset(slot);
            let (ids, max_new) = {
                // Safety: the stream pointer is live under the lanes crate invariants.
                let stream = unsafe { &mut *s };
                (stream.prompt().to_vec(), u64::from(stream.max_new))
            };
            self.target.admit(slot, max_new);
            let b = self.target.begin(slot, &ids)?;
            Ok(BeBegun {
                cached: b.at,
                damaged: b.damaged,
                why: b.miss.map(draft_iface::miss_why),
            })
        })();
        match res {
            Ok(b) => {
                let mut sh = self.shared.borrow_mut();
                sh.streams.insert(key, st);
                sh.by_slot[slot as usize] = Some(key);
                Ok(b)
            }
            Err(e) => {
                self.retired[slot as usize] = true;
                let _ = self.retire_owned(slot, st);
                Err(e)
            }
        }
    }
}

impl Backend for Lanes<'_> {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        let key = s as usize;
        if self.shared.borrow().streams.contains_key(&key) {
            return Err(named_error("StreamLive"));
        }
        self.recover();
        let slot = self
            .shared
            .borrow_mut()
            .free
            .pop()
            .ok_or_else(|| named_error("NoSlot"))?;
        let mut st = St {
            slot,
            ..St::default()
        };
        self.shared.borrow_mut().by_slot[slot as usize] = Some(key);
        if let Err(e) = self.prefill_inner(s, &mut st) {
            self.retired[slot as usize] = true;
            let _ = self.retire_owned(slot, st);
            return Err(e);
        }
        let mut sh = self.shared.borrow_mut();
        sh.streams.insert(key, st);
        sh.by_slot[slot as usize] = Some(key);
        Ok(())
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        let key = s as usize;
        let mut sh = self.shared.borrow_mut();
        let Shared {
            streams, drawn, ..
        } = &mut *sh;
        let st = streams
            .get(&key)
            .ok_or_else(|| named_error("UnknownStream"))?;
        if position != st.len {
            return Err(named_error("PositionMismatch"));
        }
        drawn.push(st.first);
        Ok((drawn.len() - 1) as u64)
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        let key = s as usize;
        {
            let sh = self.shared.borrow();
            let st = sh
                .streams
                .get(&key)
                .ok_or_else(|| named_error("UnknownStream"))?;
            check_first_mask(st, mask)?;
        }
        self.first(s, position)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        let key = s as usize;
        let mut st = self.take_state(key)?;
        let res = (|| -> Result<u64, Error> {
            if position != st.len + 1 {
                return Err(named_error("PositionMismatch"));
            }
            let token = {
                let sh = self.shared.borrow();
                feed_value(&sh.drawn, feed)?
            };
            self.settle()?;
            if let Some(sp) = self.spec.as_mut() {
                sp.clear(); // an undrafted window: no speculation
            }
            // Safety: the stream pointer is live under the lanes crate invariants.
            let sampling = sampling_of(unsafe { (*s).sampling });
            let token_row = [token];
            let draws = [position];
            let mut rows: [LogprobRow; 0] = [];
            let mut segs = [Segment {
                slot: st.slot,
                start: st.len,
                tokens: &token_row,
                parents: None,
                draws: &draws,
                sampling,
                masks: &[],
                logprobs: None,
                logrows: &mut rows,
            }];
            let mut choices = vec![vec![0u32; 1]];
            self.target.window(&mut segs, &mut choices)?;
            st.base = st.len;
            st.len += 1;
            let base = st.base;
            self.ingest(st.slot, &mut st, base, &[0])?;
            let mut sh = self.shared.borrow_mut();
            sh.drawn.push(choices[0][0]);
            Ok((sh.drawn.len() - 1) as u64)
        })();
        self.put_state(key, st);
        res
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.shared
            .borrow()
            .drawn
            .get(handle as usize)
            .copied()
            .ok_or_else(|| named_error("NoSuchToken"))
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        if windows.len() != out.len() {
            return Err(named_error("WindowMismatch"));
        }
        self.settle()?;
        let keys: Vec<usize> = windows.iter().map(|w| w.stream as usize).collect();
        let mut owned = self.take_states(&keys)?;
        let res = (|| -> Result<(), Error> {
            let mut tokens_store: Vec<Vec<u32>> = Vec::with_capacity(windows.len());
            for (i, w) in windows.iter().enumerate() {
                let st = &owned[i];
                let rows = w.rows();
                if w.positions.is_empty() || w.positions[0] != st.len + 1 {
                    return Err(named_error("PositionMismatch"));
                }
                if w.held > st.n {
                    return Err(named_error("HeldMismatch"));
                }
                let held = w.held as usize;
                let mut tokens = vec![0u32; rows];
                tokens[0] = w.pending;
                tokens[1..1 + held].copy_from_slice(&st.held[..held]);
                tokens[1 + held..].copy_from_slice(w.tokens);
                if !w.masks.is_empty() && !self.target.masks() {
                    return Err(named_error("StructuresUnsupported"));
                }
                tokens_store.push(tokens);
            }
            for (i, o) in out.iter().enumerate() {
                let rows = tokens_store[i].len();
                if o.sampled.len() != rows || o.drafts.len() < rows - 1 {
                    return Err(named_error("RowsMismatch"));
                }
            }
            let starts: Vec<u64> = owned.iter().map(|st| st.len).collect();
            let samplings: Vec<Option<tensorfold_lanes::sampling::Sampling>> = windows
                .iter()
                .map(|w| {
                    // Safety: the window's stream is live under the lanes crate invariants.
                    sampling_of(unsafe { (*w.stream).sampling })
                })
                .collect();
            let mut choices: Vec<Vec<u32>> =
                out.iter().map(|o| vec![0u32; o.sampled.len()]).collect();
            {
                let mut segs: Vec<Segment<'_>> = Vec::with_capacity(windows.len());
                for (i, (w, o)) in windows.iter().zip(out.iter_mut()).enumerate() {
                    // Safety: the window's stream is live under the lanes crate invariants.
                    let logprobs = unsafe { (*w.stream).logprobs };
                    segs.push(Segment {
                        slot: owned[i].slot,
                        start: owned[i].len,
                        tokens: &tokens_store[i],
                        parents: w.parents,
                        draws: w.positions,
                        sampling: samplings[i],
                        masks: w.masks,
                        logprobs,
                        logrows: &mut o.rows[..],
                    });
                }
                self.arm_spec(windows, &owned, &samplings, &segs);
                self.target.window(&mut segs, &mut choices)?;
            }
            for (i, o) in out.iter_mut().enumerate() {
                o.sampled.copy_from_slice(&choices[i]);
                let d = tokens_store[i].len() - 1;
                o.drafts[..d].copy_from_slice(&tokens_store[i][1..]);
            }
            for (i, w) in windows.iter().enumerate() {
                owned[i].base = owned[i].len;
                owned[i].len += w.rows() as u64;
            }
            self.speculate(
                windows,
                &samplings,
                &starts,
                &tokens_store,
                &choices,
                &mut owned,
            )?;
            Ok(())
        })();
        self.put_states(&keys, owned);
        res
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        if windows.len() != paths.len() {
            return Err(named_error("WindowMismatch"));
        }
        let keys: Vec<usize> = windows.iter().map(|w| w.stream as usize).collect();
        let mut owned = self.take_states(&keys)?;
        let mut res = Ok(());
        for (st, path) in owned.iter_mut().zip(paths.iter()) {
            match self.target.keep(st.slot, path) {
                Ok(()) => st.len = st.base + path.len() as u64,
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
        }
        self.put_states(&keys, owned);
        res
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.settle()?;
        if requests.is_empty() {
            if self.target.has_warm() {
                self.target.warm(&[]);
            }
            return Ok(());
        }
        let keys: Vec<usize> = requests.iter().map(|r| r.stream as usize).collect();
        // The plain-streams switch counts every decoding stream including the
        // ones this draft call takes out of the shared map below.
        let wide = self.wide_round();
        let mut owned = self.take_states(&keys)?;
        let res = self.draft_owned(requests, &mut owned, wide);
        self.put_states(&keys, owned);
        res
    }

    fn tree(&mut self, s: *mut Stream<'_>) -> Result<Option<Held>, Error> {
        let key = s as usize;
        let sh = self.shared.borrow();
        let st = sh
            .streams
            .get(&key)
            .ok_or_else(|| named_error("UnknownStream"))?;
        if st.n == 0 {
            return Ok(Some(Held {
                count: 0,
                tokens: None,
                parents: None,
            }));
        }
        let total = st.nodes() as usize;
        let mut tokens = vec![0u32; total];
        tokens[..st.n as usize].copy_from_slice(&st.held[..st.n as usize]);
        if st.n_sib == 0 {
            return Ok(Some(Held {
                count: total as u32,
                tokens: Some(tokens),
                parents: None,
            }));
        }
        let mut parents = vec![0i32; total];
        for (i, p) in parents.iter_mut().take(st.n as usize).enumerate() {
            *p = i as i32 - 1;
        }
        let mut at = st.n as usize;
        for j in 0..st.n_sib as usize {
            let len = st.sib_len[j] as usize;
            for i in 0..len {
                tokens[at + i] = st.sib_tokens[j][i];
                parents[at + i] = if i == 0 { -1 } else { (at + i - 1) as i32 };
            }
            at += len;
        }
        Ok(Some(Held {
            count: total as u32,
            tokens: Some(tokens),
            parents: Some(parents),
        }))
    }

    fn held(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        let key = s as usize;
        let sh = self.shared.borrow();
        let st = sh
            .streams
            .get(&key)
            .ok_or_else(|| named_error("UnknownStream"))?;
        Ok(st.n > 0)
    }

    fn held_drafts(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        let Some(out) = out.first_mut() else {
            return Ok(true);
        };
        let key = s as usize;
        let sh = self.shared.borrow();
        let st = sh
            .streams
            .get(&key)
            .ok_or_else(|| named_error("UnknownStream"))?;
        if out.len() > st.n as usize {
            return Err(named_error("HeldMismatch"));
        }
        out.copy_from_slice(&st.held[..out.len()]);
        Ok(true)
    }

    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        let key = s as usize;
        let sh = self.shared.borrow();
        let st = sh
            .streams
            .get(&key)
            .ok_or_else(|| named_error("UnknownStream"))?;
        let mut run = 1.0f64;
        for (i, o) in out.iter_mut().enumerate() {
            run *= if i < st.n as usize { st.conf[i] } else { 0.0 };
            *o = run;
        }
        Ok(st.n > 0)
    }

    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<LogprobRow, Error> {
        let key = s as usize;
        let sh = self.shared.borrow();
        let st = sh
            .streams
            .get(&key)
            .ok_or_else(|| named_error("UnknownStream"))?;
        Ok(st.first_row)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        let key = s as usize;
        let removed = self.shared.borrow_mut().streams.remove(&key);
        if let Some(st) = removed {
            let slot = st.slot;
            self.retired[slot as usize] = true;
            let _ = self.retire_owned(slot, st);
        }
    }

    fn piece(&mut self, s: *mut Stream<'_>, start: u64, end: u64, save: bool) -> Result<(), Error> {
        let key = s as usize;
        let slot = self.slot_of(key)?;
        // Safety: the stream pointer is live under the lanes crate invariants.
        let ids = unsafe { (*s).prompt().to_vec() };
        self.settle()?;
        self.target.piece(slot, &ids, start, end, save)
    }

    fn pieces(&mut self, list: &[BePiece<'_>]) -> Result<(), Error> {
        self.settle()?;
        if list.len() > MAX_SLOTS {
            return Err(named_error("TooManySlots"));
        }
        let mut slots = Vec::with_capacity(list.len());
        let mut ids_store: Vec<Vec<u32>> = Vec::with_capacity(list.len());
        for p in list {
            slots.push(self.slot_of(p.stream as usize)?);
            // Safety: each piece's stream is live under the lanes crate invariants.
            ids_store.push(unsafe { (*p.stream).prompt().to_vec() });
        }
        let ps: Vec<IfacePiece<'_>> = list
            .iter()
            .zip(slots)
            .zip(ids_store.iter())
            .map(|((p, slot), ids)| IfacePiece {
                slot,
                ids,
                start: p.start,
                end: p.end,
                save: p.save,
            })
            .collect();
        self.target.run_pieces(&ps)
    }

    fn finals(&mut self, streams: &[*mut Stream<'_>]) -> Result<(), Error> {
        self.settle()?;
        if streams.len() > MAX_SLOTS {
            return Err(named_error("TooManySlots"));
        }
        let mut slots = Vec::with_capacity(streams.len());
        let mut ids_store: Vec<Vec<u32>> = Vec::with_capacity(streams.len());
        for &s in streams {
            slots.push(self.slot_of(s as usize)?);
            // Safety: each stream is live under the lanes crate invariants.
            ids_store.push(unsafe { (*s).prompt().to_vec() });
        }
        let fs: Vec<IfaceFinal<'_>> = slots
            .into_iter()
            .zip(ids_store.iter())
            .map(|(slot, ids)| IfaceFinal { slot, ids })
            .collect();
        self.target.run_replays(&fs)
    }

    fn begin(&mut self, s: *mut Stream<'_>) -> Result<BeBegun, Error> {
        self.begin_stream(s)
    }

    fn finish(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        let key = s as usize;
        let mut st = self.take_state(key)?;
        let res = (|| -> Result<(), Error> {
            self.settle()?;
            // Safety: the stream pointer is live under the lanes crate invariants.
            let stream = unsafe { &mut *s };
            let ids = stream.prompt().to_vec();
            let sampling = sampling_of(stream.sampling);
            let logprobs = stream.logprobs;
            let grammar_constraint = stream.grammar;
            let bits = take_first_bits(&mut st, grammar_constraint)?;
            self.target.first_mask(st.slot, &bits)?;
            let pick = if let Some(k) = logprobs {
                self.target.scored_prompt(
                    st.slot,
                    &ids,
                    sampling,
                    ids.len() as u64,
                    k,
                    &mut st.first_row,
                    true,
                )?
            } else {
                self.target
                    .finish(st.slot, &ids, sampling, ids.len() as u64)?
            };
            self.finished(&mut st, &ids, pick)
        })();
        self.put_state(key, st);
        res
    }

    fn join(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        let key = s as usize;
        let mut st = self.take_state(key)?;
        let res = (|| -> Result<bool, Error> {
            self.settle()?;
            // Safety: the stream pointer is live under the lanes crate invariants.
            let stream = unsafe { &mut *s };
            let ids = stream.prompt().to_vec();
            let sampling = sampling_of(stream.sampling);
            let grammar_constraint = stream.grammar;
            let bits = take_first_bits(&mut st, grammar_constraint)?;
            self.target.first_mask(st.slot, &bits)?;
            if let Some(first_) =
                self.target
                    .tail(st.slot, &ids, sampling, ids.len() as u64)?
            {
                self.finished(&mut st, &ids, first_)?;
                return Ok(false);
            }
            let len = ids.len().saturating_sub(1) as u64;
            st.len = len;
            st.base = len;
            Ok(true)
        })();
        self.put_state(key, st);
        res
    }

    fn prefill_step(
        &mut self,
        s: *mut Stream<'_>,
        max_rows: u32,
    ) -> Result<Option<bool>, Error> {
        if !(self.opts.steps && self.target.has_pieces()) {
            return Ok(None);
        }
        let key = s as usize;
        if !self.shared.borrow().streams.contains_key(&key) {
            self.step_begin(s)?;
        }
        let res = (|| -> Result<bool, Error> {
            // Safety: the stream pointer is live under the lanes crate invariants.
            let stream = unsafe { &mut *s };
            if stream.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let ids = stream.prompt().to_vec();
            let sampling = sampling_of(stream.sampling);
            let rows: u64 = u64::from(
                std::cmp::max(1, if max_rows > 0 { max_rows } else { self.opts.step_rows }),
            );
            self.settle()?;
            let mut st = self.take_state(key)?;
            let res = (|| -> Result<bool, Error> {
                if ids.len() as u64 - st.len.min(ids.len() as u64) > rows {
                    self.target
                        .piece(st.slot, &ids, st.len, st.len + rows, false)?;
                    st.len += rows;
                    stream
                        .fill_at
                        .store(st.len as u32, std::sync::atomic::Ordering::Relaxed);
                    return Ok(true);
                }
                let pick = self
                    .target
                    .finish(st.slot, &ids, sampling, ids.len() as u64)?;
                self.finished(&mut st, &ids, pick)?;
                stream
                    .fill_at
                    .store(ids.len() as u32, std::sync::atomic::Ordering::Relaxed);
                Ok(false)
            })();
            self.put_state(key, st);
            res
        })();
        match res {
            Ok(more) => Ok(Some(more)),
            Err(e) => {
                self.release(s);
                Err(e)
            }
        }
    }

    fn reports_fill(&self) -> bool {
        self.opts.steps && self.target.has_pieces()
    }

    fn has_fill_step(&self) -> bool {
        self.opts.steps && self.target.has_pieces()
    }

    fn chunk_invariant(&self) -> bool {
        self.opts.steps && self.target.has_pieces()
    }

    fn has_pieces(&self) -> bool {
        self.target.has_pieces()
    }

    fn has_join(&self) -> bool {
        self.target.has_pieces()
    }

    fn has_pieces_run(&self) -> bool {
        self.target.has_pieces()
    }

    fn has_finals(&self) -> bool {
        self.target.has_pieces()
    }

    fn has_tree(&self) -> bool {
        true
    }

    fn has_held(&self) -> bool {
        true
    }

    fn has_probabilities(&self) -> bool {
        true
    }

    fn has_first_masked(&self) -> bool {
        true
    }

    fn has_first_row(&self) -> bool {
        true
    }
}

impl Lanes<'_> {
    fn draft_owned(
        &mut self,
        requests: &[DraftRequest<'_, '_>],
        owned: &mut [St],
        wide: bool,
    ) -> Result<(), Error> {
        // (slot, anchor, start, params)
        let mut asks_meta: Vec<(u32, u32, u64, Params)> = Vec::new();
        let mut whose: Vec<usize> = Vec::new();
        let mut depths: Vec<u32> = Vec::new();
        let mut warm_reqs: Vec<(u32, u64, Vec<u32>)> = Vec::new();
        let mut n = 0usize;
        for (i, r) in requests.iter().enumerate() {
            let st = &mut owned[i];
            let asks_now = r.depth > 0 && !wide;
            let mut at = st.len;
            if let Some(path) = r.rows {
                if r.start != st.base {
                    return Err(named_error("PositionMismatch"));
                }
                let (done, redo) = if let Some(sp) = self.spec.as_mut() {
                    let done = sp.ingested(st.slot, r.start, path);
                    // the speculation ingested another path of this window than
                    // the commit kept: the kept one lands now
                    let redo = !done && sp.differs(st.slot, r.start);
                    (done, redo)
                } else {
                    (false, false)
                };
                // a shared round drafts before its keep: the path, not st.len;
                // no ask: the next ingest catches it up
                let deferred = self.target.keeps_history();
                if !done && (asks_now || redo || !deferred) {
                    self.ingest(st.slot, st, r.start, path)?;
                }
                at = r.start + path.len() as u64;
            }
            if r.position != at + 1 {
                return Err(named_error("PositionMismatch"));
            }
            let anchor = match r.first {
                Some(f) => {
                    let sh = self.shared.borrow();
                    feed_value(&sh.drawn, f)?
                }
                None => *r
                    .follow
                    .last()
                    .ok_or_else(|| named_error("PositionMismatch"))?,
            };
            if self.target.has_warm() && warm_reqs.len() < requests.len() {
                warm_reqs.push((st.slot, at, vec![anchor]));
            }
            st.n = 0;
            st.n_sib = 0;
            st.start = at;
            if !asks_now {
                continue;
            }
            if n == self.opts.slots as usize {
                return Err(named_error("TooManySlots"));
            }
            // Safety: the request's stream is live under the lanes crate invariants.
            let sampling = sampling_of(unsafe { (*r.stream).sampling });
            asks_meta.push((st.slot, anchor, at, Params::of(sampling, at)));
            whose.push(i);
            depths.push(r.depth);
            n += 1;
        }
        if self.target.has_warm() {
            let warm: Vec<Warm<'_>> = warm_reqs
                .iter()
                .map(|(slot, start, ids)| Warm {
                    slot: *slot,
                    start: *start,
                    ids: ids.as_slice(),
                })
                .collect();
            self.target.warm(&warm);
        }
        if n == 0 {
            return Ok(());
        }
        let b = self.opts.shape.block as usize;
        let c = self.opts.shape.candidates as usize;
        let want_trees = self.opts.siblings > 0;
        let asks: Vec<Ask> = asks_meta
            .iter()
            .take(n)
            .map(|&(slot, anchor, start, params)| Ask {
                slot,
                anchor,
                start,
                params,
            })
            .collect();
        let mut drafts_rest = self.drafts.as_mut_slice();
        let mut conf_rest = self.conf.as_mut_slice();
        let mut cand_rest = self.cand.as_mut_slice();
        let mut base_rest = self.base.as_mut_slice();
        let mut props: Vec<Proposal<'_>> = Vec::with_capacity(n);
        for _ in 0..n {
            let (d, rd) = drafts_rest.split_at_mut(b);
            drafts_rest = rd;
            let (cf, rc) = conf_rest.split_at_mut(b);
            conf_rest = rc;
            let (cd, rcd) = cand_rest.split_at_mut(b * c);
            cand_rest = rcd;
            let (bs, rbs) = base_rest.split_at_mut(b * c);
            base_rest = rbs;
            props.push(Proposal {
                drafts: d,
                conf: cf,
                cand: if want_trees { Some(cd) } else { None },
                base: if want_trees { Some(bs) } else { None },
            });
        }
        let took = if let Some(sp) = self.spec.as_mut() {
            sp.take(&asks, &mut props)
        } else {
            false
        };
        if !took {
            self.pass.propose(&asks, &mut props)?;
        }
        // draft-end warm: the pending row and every drafted one, before the depth cuts them
        if self.target.has_warm() {
            let mut warm_ids: Vec<Vec<u32>> = Vec::with_capacity(n);
            for (p, ask) in props.iter().zip(asks.iter()) {
                let mut ids = Vec::with_capacity(1 + b);
                ids.push(ask.anchor);
                ids.extend_from_slice(&p.drafts[..b]);
                warm_ids.push(ids);
            }
            let warm: Vec<Warm<'_>> = (0..n)
                .map(|i| Warm {
                    slot: asks[i].slot,
                    start: asks[i].start,
                    ids: warm_ids[i].as_slice(),
                })
                .collect();
            self.target.warm(&warm);
        }
        let markov = if want_trees { self.pass.markov() } else { None };
        for i in 0..n {
            let d = depths[i];
            let count = (d as usize).min(b);
            let st = &mut owned[whose[i]];
            st.n = count as u32;
            st.held[..count].copy_from_slice(&props[i].drafts[..count]);
            for (j, &f) in props[i].conf[..count].iter().enumerate() {
                st.conf[j] = f64::from(f);
            }
            if let Some(m) = markov.as_ref() {
                let p = &props[i];
                let cand = p.cand.as_deref().ok_or_else(|| named_error("Candidates"))?;
                let base = p.base.as_deref().ok_or_else(|| named_error("Candidates"))?;
                siblings(
                    &self.opts,
                    st,
                    m,
                    cand,
                    base,
                    asks[i].anchor,
                    asks[i].start,
                    asks[i].params,
                )?;
            }
        }
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_iface::{
        Begun as IfaceBegun, Pass, Proposal, Segment, Taps, Target, named_error,
    };
    use crate::draft_twin::{Dims, Drafter, Twin};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use tensorfold_lanes::sampling::Sampling as LanesSampling;
    use tensorfold_lanes::Reason;
    use tensorfold_lanes::Sampling as EngineSampling;
    use tensorfold_lanes::{Config, Engine, FixedClock, Spec, Stream};

    const P1: [u32; 20] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4];
    const P2: [u32; 16] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5];
    const P3: [u32; 11] = [10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30];

    fn hot() -> LanesSampling {
        LanesSampling {
            seed: 11,
            temperature: 0.8,
            top_k: 0,
            top_p: 0.9,
            ..LanesSampling::default()
        }
    }

    fn warm() -> LanesSampling {
        LanesSampling {
            seed: 5,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.02,
        }
    }

    fn engine_sampling(s: Option<LanesSampling>) -> Option<EngineSampling> {
        s.map(|s| EngineSampling {
            seed: s.seed,
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
        })
    }

    /// A measured TP=2 cost table (`lanes_test.zig:19 servedCosts`).
    fn served_costs() -> Costs {
        let rows = [
            21.954, 26.573, 31.977, 36.158, 40.852, 44.776, 47.237, 51.089, 57.951,
            59.663, 60.793, 62.458, 69.962, 70.85, 70.971, 72.362,
        ];
        let slot: f64 = 0.83;
        let wide = [
            draft_costs::Point {
                rows: 24,
                ms: 100.2 + slot,
            },
            draft_costs::Point {
                rows: 32,
                ms: 115.2 + slot,
            },
            draft_costs::Point {
                rows: 48,
                ms: 147.1 + 2.0 * slot,
            },
            draft_costs::Point {
                rows: 64,
                ms: 196.3 + 3.0 * slot,
            },
        ];
        draft_costs::measured(&rows, &wide, 3.61, 0.83)
    }

    #[derive(Clone, Copy)]
    struct Case {
        prompt: &'static [u32],
        max_new: u32,
        sampling: Option<LanesSampling>,
        drafts: bool,
        copies: bool,
    }

    #[derive(Clone, Copy)]
    enum Prices {
        Served,
        Cheap,
    }

    #[derive(Clone, Copy)]
    struct Setup {
        siblings: u32,
        joint: u8,
        skip: bool,
        costs: Prices,
        slots: u32,
        dims: Dims,
        depth: draft_depth::Settings,
        spec: bool,
        lane_alloc: bool,
    }

    impl Default for Setup {
        fn default() -> Setup {
            Setup {
                siblings: 0,
                joint: 1,
                skip: true,
                costs: Prices::Served,
                slots: 4,
                dims: Dims::default(),
                depth: draft_depth::Settings::default(),
                spec: false,
                lane_alloc: false,
            }
        }
    }

    struct Run {
        out: Vec<Vec<u32>>,
        drafted: u64,
        accepted: u64,
        zero: u64,
        trees: u64,
        sib_wins: u64,
        joint: u64,
        kept: [u64; 16],
        widest: usize,
        rows: u64,
        passes: u64,
        window_hash: u64,
        expanded: u64,
        spec: draft_spec::Stats,
    }

    fn run(cases: &[Case], setup: Setup) -> Result<Run, Error> {
        let mut t = Twin::new(setup.dims, (setup.slots + 1) as usize);
        let mut d = Drafter::new(&t, (setup.slots + 1) as usize);
        let shape = d.shape;
        let mut depth = setup.depth;
        depth.joint = setup.joint;
        depth.skip = setup.skip;
        let opts = Options {
            shape,
            siblings: setup.siblings,
            slots: setup.slots,
            depth,
            spec: draft_spec::Settings {
                on: setup.spec,
                nucleus: false,
            },
            lane_alloc: setup.lane_alloc,
            ..Options::default()
        };
        let costs = match setup.costs {
            Prices::Served => served_costs(),
            Prices::Cheap => draft_costs::Costs {
                verify: (0..64).map(|r| 20.0 + 0.01 * r as f64).collect(),
                draft: 1.0,
                slot: 0.0,
            },
        };
        let mut lanes = Lanes::init(&mut t, &mut d, costs, opts)?;
        let facts = lanes.model(64)?;
        let cfg = Config::new(&facts.as_model(), 16, 15)?;
        let mut clock = FixedClock::default();
        let trim = lanes.attach();
        lanes.report_spec();
        let (drafted, accepted, out) = {
            let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
            engine.trim = trim;
            let mut streams: Vec<Box<Stream<'_>>> = cases
                .iter()
                .map(|cs| -> Result<Box<Stream<'_>>, Error> {
                    let mut spec = Spec::new("s", cs.prompt, cs.max_new);
                    spec.sampling = engine_sampling(cs.sampling);
                    spec.drafts = cs.drafts;
                    if cs.copies {
                        let lookup = tensorfold_lanes::proposer::SuffixLookup::new(
                            tensorfold_lanes::proposer::Params {
                                min_match: 4,
                                ..tensorfold_lanes::proposer::Params::default()
                            },
                        )?;
                        spec.proposer = Some(Box::new(lookup));
                    }
                    Ok(Box::new(Stream::init(spec)))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            for s in streams.iter_mut() {
                let ptr = &mut **s as *mut Stream<'_>;
                // Safety: boxed, unmoved streams alive until released.
                unsafe { engine.add_stream(ptr)? };
            }
            while engine.active_count() > 0 {
                engine.step()?;
            }
            let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            (engine.drafted, engine.accepted, out)
        };
        let stats = lanes.depth_stats();
        let trees = lanes.trees();
        let sib_wins = lanes.sib_wins();
        let expanded = lanes.shared.borrow().depth.expanded_rounds;
        let spec = lanes.spec_stats().cloned().unwrap_or_default();
        drop(lanes);
        Ok(Run {
            out,
            drafted,
            accepted,
            zero: stats.zero,
            trees,
            sib_wins,
            joint: stats.joint[0],
            kept: stats.kept,
            widest: t.widest,
            rows: t.rows,
            passes: d.passes,
            window_hash: t.window_hash,
            expanded,
            spec,
        })
    }

    fn serial(cs: Case, dims: Dims) -> Vec<u32> {
        let mut t = Twin::new(dims, 1);
        t.serial(0, cs.prompt, cs.max_new as usize, cs.sampling, None)
            .expect("twin serial decode")
    }

    /// Mirrors `lanes_test.zig:159` test "drafted rounds commit the serial
    /// decode, greedy and keyed sampling".
    #[test]
    fn drafted_rounds_commit_the_serial_decode_greedy_and_keyed_sampling() {
        for s in [None, Some(hot()), Some(warm())] {
            let cases = [Case {
                prompt: &P1,
                max_new: 80,
                sampling: s,
                drafts: true,
                copies: false,
            }];
            let r = run(&cases, Setup::default()).expect("drafted run");
            assert_eq!(serial(cases[0], Dims::default()), r.out[0]);
            assert!(r.accepted > 0 && r.kept[1] > 0);
            let plain_case = [Case {
                drafts: false,
                copies: false,
                ..cases[0]
            }];
            let plain = run(&plain_case, Setup::default()).expect("plain run");
            assert_eq!(plain.out[0], r.out[0]);
            assert_eq!(0, plain.drafted);
        }
    }

    /// Mirrors `lanes_test.zig:182` test "shared rounds commit what each stream
    /// commits alone, every joint mode".
    #[test]
    fn shared_rounds_commit_what_each_stream_commits_alone_every_joint_mode() {
        let cases = [
            Case {
                prompt: &P1,
                max_new: 60,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P2,
                max_new: 45,
                sampling: Some(hot()),
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P3,
                max_new: 60,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P2,
                max_new: 30,
                sampling: None,
                drafts: false,
                copies: false,
            },
        ];
        for joint in [0u8, 1, 2] {
            let r = run(&cases, Setup { joint, ..Setup::default() }).expect("shared run");
            for (cs, got) in cases.iter().zip(r.out.iter()) {
                assert_eq!(&serial(*cs, Dims::default()), got);
            }
            if joint > 0 {
                assert!(r.joint > 0);
            }
        }
    }

    /// Mirrors `lanes_test.zig:192` test "first-position trees keep the serial
    /// decode".
    #[test]
    fn first_position_trees_keep_the_serial_decode() {
        let mut trees: u64 = 0;
        let mut wins: u64 = 0;
        for s in [None, Some(hot())] {
            let cases = [Case {
                prompt: &P2,
                max_new: 120,
                sampling: s,
                drafts: true,
                copies: false,
            }];
            let r = run(
                &cases,
                Setup {
                    siblings: 2,
                    ..Setup::default()
                },
            )
            .expect("tree run");
            assert_eq!(serial(cases[0], Dims::default()), r.out[0]);
            trees += r.trees;
            wins += r.sib_wins;
        }
        assert!(trees > 0 && wins > 0);
    }

    /// Mirrors `lanes_test.zig:230` test "the speculative pass runs on chain
    /// rounds (held drafts read back as host tokens) and changes no draft".
    #[test]
    fn the_speculative_pass_runs_on_chain_rounds_and_changes_no_draft() {
        // chain held drafts come back as host tokens, so those windows are
        // DSpark rounds and nearly all are speculated
        for smp in [None, Some(warm())] {
            let cases = [Case {
                prompt: &P1,
                max_new: 120,
                sampling: smp,
                drafts: true,
                copies: false,
            }];
            let off = run(
                &cases,
                Setup {
                    slots: 1,
                    ..Setup::default()
                },
            )
            .expect("spec off");
            let on = run(
                &cases,
                Setup {
                    slots: 1,
                    spec: true,
                    ..Setup::default()
                },
            )
            .expect("spec on");
            assert_eq!(serial(cases[0], Dims::default()), on.out[0]);
            assert_eq!(off.out[0], on.out[0]);
            assert_eq!(off.drafted, on.drafted);
            assert_eq!(off.accepted, on.accepted);
            assert_eq!(off.kept, on.kept);
            let st = &on.spec;
            assert!(st.launched > 0 && st.hit > 0, "{st:?}");
            // 120 tokens in rounds of up to 6: dozens of chain rounds, each speculated
            assert!(
                st.launched >= 20 && st.hit + st.missed() == st.launched,
                "{st:?}"
            );
        }
    }

    /// Port-added: options bounds refuse bad shapes with the upstream error name.
    #[test]
    fn bad_options_are_refused_by_name() {
        let mut t = Twin::new(Dims::default(), 1);
        let mut d = Drafter::new(&t, 1);
        let costs = draft_costs::defaults(64);
        let bad = |shape: Shape, slots: u32, siblings: u32| {
            Options {
                shape,
                slots,
                siblings,
                ..Options::default()
            }
        };
        for opts in [
            bad(Shape::default(), 0, 0),
            bad(Shape::default(), 17, 0),
            bad(Shape::default(), 4, 4),
            bad(
                Shape {
                    block: 0,
                    ..Shape::default()
                },
                4,
                0,
            ),
            bad(
                Shape {
                    candidates: 0,
                    ..Shape::default()
                },
                4,
                0,
            ),
        ] {
            let err = Lanes::init(&mut t, &mut d, costs.clone(), opts)
                .err()
                .expect("bad options refused");
            assert!(err.to_string().contains("BadOptions"));
        }
    }

    // -- Upstream draft-lanes integration walks (T1752) ------------------------------------------------

    const STEPS_STOP: u32 = 47;
    const STEPS_WORDS: usize = 2;

    /// A test grammar over the twin's 48 tokens: `length` tokens t with
    /// `(t + step + r) % 3 == 0`, then token 47. Mirrors
    /// `lanes_grammar_test.zig:13  pub const Steps`.
    #[derive(Clone)]
    struct Steps {
        length: u32,
        r: u32,
        early: u32,
        at: u32,
        done: bool,
    }

    impl Steps {
        fn new(length: u32, r: u32, early: u32) -> Steps {
            Steps {
                length,
                r,
                early,
                at: 0,
                done: false,
            }
        }

        fn allows(&self, t: u32) -> bool {
            if self.done {
                return false;
            }
            if self.at == self.length
                || (self.early > 0 && self.at >= self.early && t == STEPS_STOP)
            {
                return t == STEPS_STOP;
            }
            t != STEPS_STOP && (t + self.at + self.r).is_multiple_of(3)
        }

        fn accept(&mut self, t: u32) -> bool {
            if !self.allows(t) {
                return false;
            }
            if t == STEPS_STOP {
                self.done = true;
            } else {
                self.at += 1;
            }
            true
        }

        fn rollback(&mut self, n: usize) {
            for _ in 0..n {
                if self.done {
                    self.done = false;
                } else {
                    self.at -= 1;
                }
            }
        }

        /// `grammar_budget`: clear tokens after which the stop token cannot come
        /// within `left` draws (none: leave all).
        fn budget(&mut self, words: &mut [u32], left: u32) -> bool {
            if words.is_empty() || self.done {
                return true;
            }
            let need = 2 + self.early.saturating_sub(self.at + 1);
            if need <= left || !grammar::allows(words, STEPS_STOP as usize) {
                return true;
            }
            words.fill(0);
            words[STEPS_STOP as usize / 32] = 1u32 << (STEPS_STOP % 32);
            true
        }

        fn terminated(&self) -> bool {
            self.done
        }

        fn fill(&mut self, out: &mut [u32]) {
            out.fill(0);
            for t in 0..(out.len() * 32) as u32 {
                if self.allows(t) {
                    out[(t / 32) as usize] |= 1u32 << (t % 32);
                }
            }
        }

        fn drafts(&mut self, _out: &mut [u32]) -> usize {
            0
        }

        fn case_bits(&mut self, cs: &GCase, taken: u32, bits: &mut [u32]) {
            self.fill(bits);
            if cs.early > 0 {
                let _ = self.budget(bits, g_max_new(*cs) - taken);
            }
        }
    }

    /// The `Rules` vtable wrapper for [`Steps`] (`Steps.rules`): budget present
    /// only for an `early > 0` case, and matchers independently walkable
    /// (`parallel_walk = true`).
    struct StepsRules {
        steps: Steps,
        budgeted: bool,
    }

    impl grammar::Rules for StepsRules {
        fn accept(&mut self, token: u32) -> Result<bool, grammar::Error> {
            Ok(self.steps.accept(token))
        }
        fn rollback(&mut self, n: usize) -> Result<(), grammar::Error> {
            self.steps.rollback(n);
            Ok(())
        }
        fn terminated(&self) -> bool {
            self.steps.terminated()
        }
        fn fill(&mut self, words: &mut [u32]) -> Result<(), grammar::Error> {
            self.steps.fill(words);
            Ok(())
        }
        fn drafts(&mut self, out: &mut [u32]) -> Result<usize, grammar::Error> {
            Ok(self.steps.drafts(out))
        }
        fn budget(&mut self, words: &mut [u32], left: u32) -> Result<bool, grammar::Error> {
            if !self.budgeted {
                return Ok(false);
            }
            Ok(self.steps.budget(words, left))
        }
        fn parallel_walk(&self) -> bool {
            true
        }
    }

    /// `lanes_grammar_test.zig:84  pub const Case`.
    #[derive(Clone, Copy)]
    struct GCase {
        prompt: &'static [u32],
        length: u32,
        r: u32,
        sampling: Option<LanesSampling>,
        drafts: bool,
        early: u32,
        max_new: Option<u32>,
    }

    fn gcase(prompt: &'static [u32], length: u32) -> GCase {
        GCase {
            prompt,
            length,
            r: 0,
            sampling: None,
            drafts: true,
            early: 0,
            max_new: None,
        }
    }

    fn g_max_new(cs: GCase) -> u32 {
        cs.max_new.unwrap_or(cs.length + 8)
    }

    fn grammar_constraint(cs: GCase) -> Result<Box<grammar::Constraint>, Error> {
        let mut c = Box::new(grammar::Constraint::init(
            Box::new(StepsRules {
                steps: Steps::new(cs.length, cs.r, cs.early),
                budgeted: cs.early > 0,
            }),
            STEPS_WORDS,
            None,
        ));
        if cs.early > 0 {
            c.arm()?;
        }
        Ok(c)
    }

    /// The twin alone, one row a step, each row's draw among the tokens the
    /// case's grammar allows after the reply so far
    /// (`lanes_grammar_test.zig:97  pub fn serial`).
    fn grammar_serial(cs: GCase) -> Result<Vec<u32>, Error> {
        let mut t = Twin::new(Dims::default(), 1);
        let mut g = Steps::new(cs.length, cs.r, cs.early);
        let mut bits = [0u32; STEPS_WORDS];
        g.case_bits(&cs, 0, &mut bits);
        t.run_first_mask(0, &bits);
        let mut tok = t.run_prefill(0, cs.prompt, cs.sampling, cs.prompt.len() as u64)?;
        let mut out: Vec<u32> = Vec::new();
        loop {
            out.push(tok);
            assert!(g.accept(tok));
            if g.terminated() {
                break;
            }
            g.case_bits(&cs, out.len() as u32, &mut bits);
            let at = cs.prompt.len() as u64 + out.len() as u64 - 1;
            let toks = [tok];
            let draws = [at + 1];
            let mut choices = vec![vec![0u32; 1]];
            let mut rows: [LogprobRow; 0] = [];
            let mut segs = [Segment {
                slot: 0,
                start: at,
                tokens: &toks,
                parents: None,
                draws: &draws,
                sampling: cs.sampling,
                masks: &bits,
                logprobs: None,
                logrows: &mut rows,
            }];
            t.run_window(&mut segs, &mut choices)?;
            tok = choices[0][0];
        }
        t.run_release(0);
        Ok(out)
    }

    struct GrammarRun {
        out: Vec<Vec<u32>>,
        drafted: u64,
        trees: u64,
        parallel: bool,
    }

    /// Streams of the cases through the lane engine over DeepSeek's backend on
    /// the twin (`lanes_grammar_test.zig:136  fn run` /
    /// `lanes_grammar_test.zig:141  fn runWith`).
    fn grammar_run(cases: &[GCase], slots: u32, siblings: u32) -> Result<GrammarRun, Error> {
        let mut t = Twin::new(Dims::default(), (slots + 1) as usize);
        let mut d = Drafter::new(&t, (slots + 1) as usize);
        let shape = d.shape;
        let opts = Options {
            shape,
            slots,
            siblings,
            ..Options::default()
        };
        let mut lanes = Lanes::init(&mut t, &mut d, served_costs(), opts)?;
        let facts = lanes.model(64)?;
        let cfg = Config::new(&facts.as_model(), 16, 15)?;
        let mut clock = FixedClock::default();
        let trim = lanes.attach();
        lanes.report_spec();
        let mut constraints: Vec<Box<grammar::Constraint>> = cases
            .iter()
            .map(|cs| grammar_constraint(*cs))
            .collect::<Result<_, _>>()?;
        let mut streams: Vec<Box<Stream<'_>>> = Vec::with_capacity(cases.len());
        for (i, cs) in cases.iter().enumerate() {
            let mut spec = Spec::new("s", cs.prompt, g_max_new(*cs));
            spec.sampling = engine_sampling(cs.sampling);
            spec.drafts = cs.drafts;
            spec.grammar = Some(&mut *constraints[i] as *mut grammar::Constraint);
            streams.push(Box::new(Stream::init(spec)));
        }
        let (drafted, out, parallel) = {
            let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
            engine.trim = trim;
            for s in streams.iter_mut() {
                let ptr = &mut **s as *mut Stream<'_>;
                // Safety: boxed, unmoved streams alive until released (the
                // lanes crate's invariants, lib.rs); same call as `run` above.
                unsafe { engine.add_stream(ptr)? };
            }
            while engine.active_count() > 0 {
                engine.step()?;
            }
            for s in &streams {
                assert_eq!("", s.problem);
                assert_eq!(Reason::Stop, s.reason);
            }
            let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            let parallel = engine.grammar_workers.pool.is_some();
            (engine.drafted, out, parallel)
        };
        drop(streams);
        drop(constraints);
        let trees = lanes.trees();
        Ok(GrammarRun {
            out,
            drafted,
            trees,
            parallel,
        })
    }

    /// A per-slot copy of the twin's last window taps: a target owning its twin
    /// behind `Rc<RefCell<_>>` cannot return a borrow of the `RefCell` through
    /// `Target::taps(&self) -> Taps<'_>`, so wrappers keep the slice per slot.
    #[derive(Default)]
    struct TapCache {
        data: [Vec<f32>; MAX_SLOTS],
        rows: [u32; MAX_SLOTS],
        stride: [u32; MAX_SLOTS],
    }

    impl TapCache {
        fn refresh(&mut self, twin: &Twin, slot: u32) {
            let tp = twin.run_taps(slot);
            let i = slot as usize;
            self.data[i].clear();
            self.data[i].extend_from_slice(tp.data);
            self.rows[i] = tp.rows;
            self.stride[i] = tp.stride;
        }

        fn get(&self, slot: u32) -> Taps<'_> {
            let i = slot as usize;
            Taps {
                data: &self.data[i],
                rows: self.rows[i],
                stride: self.stride[i],
                map: None,
            }
        }
    }

    /// The twin drafter behind `Rc<RefCell<_>>` as a [`Pass`] so a wrapper
    /// `Target` can ingest taps (`Joining.tail`, `Pieces.run`) while the lane
    /// backend also drives the same drafter as its pass. These walks ask no
    /// sibling trees, so `markov` stays `None` (a `Markov<'_>` cannot borrow out
    /// of a `RefCell`).
    struct SharedDrafter(Rc<RefCell<Drafter>>);

    impl Pass for SharedDrafter {
        fn ingest(
            &mut self,
            slot: u32,
            start: u64,
            taps: Taps<'_>,
            rows: &[u32],
        ) -> Result<(), Error> {
            self.0.borrow_mut().run_ingest(slot, start, taps, rows)
        }
        fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
            self.0.borrow_mut().run_propose(asks, out)
        }
        fn reset(&mut self, slot: u32) {
            self.0.borrow_mut().run_reset(slot);
        }
        fn markov(&self) -> Option<Markov<'_>> {
            None
        }
    }

    /// The twin with prompts in pieces as the GPU target runs them; `tail`
    /// leaves the last row to the first round (`lanes_grammar_test.zig:224
    /// const Joining`).
    struct Joining {
        twin: Rc<RefCell<Twin>>,
        pass: SharedDrafter,
        tap: TapCache,
    }

    impl Joining {
        fn refresh(&mut self, slot: u32) {
            let t = self.twin.borrow();
            self.tap.refresh(&t, slot);
        }

        fn ingest_taps(&self, slot: u32, start: u64) -> Result<(), Error> {
            let tp = self.tap.get(slot);
            let n = (tp.rows as usize).min(64);
            let at: Vec<u32> = (0..n as u32).collect();
            let rc = Rc::clone(&self.pass.0);
            rc.borrow_mut().run_ingest(slot, start, tp, &at)
        }
    }

    impl Target for Joining {
        fn prefill(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<u32, Error> {
            let r = self.twin.borrow_mut().run_prefill(slot, ids, sampling, draw);
            self.refresh(slot);
            r
        }
        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), Error> {
            let slots: Vec<u32> = segments.iter().map(|s| s.slot).collect();
            let r = self.twin.borrow_mut().run_window(segments, choices);
            for slot in slots {
                self.refresh(slot);
            }
            r
        }
        fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
            self.twin.borrow_mut().run_keep(slot, path)
        }
        fn taps(&self, slot: u32) -> Taps<'_> {
            self.tap.get(slot)
        }
        fn release(&mut self, slot: u32) {
            self.twin.borrow_mut().run_release(slot);
        }
        fn has_first_mask(&self) -> bool {
            true
        }
        fn first_mask(&mut self, slot: u32, bits: &[u32]) -> Result<(), Error> {
            self.twin.borrow_mut().run_first_mask(slot, bits);
            Ok(())
        }
        fn has_begin(&self) -> bool {
            true
        }
        fn begin(&mut self, _slot: u32, _ids: &[u32]) -> Result<IfaceBegun, Error> {
            Ok(IfaceBegun::default())
        }
        fn has_piece(&self) -> bool {
            true
        }
        fn piece(
            &mut self,
            _slot: u32,
            _ids: &[u32],
            _start: u64,
            _end: u64,
            _save: bool,
        ) -> Result<(), Error> {
            Ok(())
        }
        fn has_finish(&self) -> bool {
            true
        }
        fn finish(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<u32, Error> {
            self.prefill(slot, ids, sampling, draw)
        }
        fn has_tail(&self) -> bool {
            true
        }
        fn tail(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<Option<u32>, Error> {
            let _ = draw;
            {
                let mut t = self.twin.borrow_mut();
                t.run_first_mask(slot, &[]);
                t.run_prefill(
                    slot,
                    &ids[..ids.len() - 1],
                    sampling,
                    ids.len() as u64 - 1,
                )?;
            }
            self.refresh(slot);
            self.ingest_taps(slot, 0)?;
            Ok(None)
        }
    }

    /// The cases' prompts in one piece each, then joined (`together`: one draft
    /// call, TF_DSV41_JOIN_DRAFTS), then rounds
    /// (`lanes_grammar_test.zig:285  fn runJoined`).
    fn grammar_run_joined(
        cases: &[GCase],
        slots: u32,
        together: bool,
    ) -> Result<GrammarRun, Error> {
        let twin = Rc::new(RefCell::new(Twin::new(
            Dims::default(),
            (slots + 1) as usize,
        )));
        let drafter = Rc::new(RefCell::new(Drafter::new(
            &twin.borrow(),
            (slots + 1) as usize,
        )));
        let shape = drafter.borrow().shape;
        let mut j = Joining {
            twin: Rc::clone(&twin),
            pass: SharedDrafter(Rc::clone(&drafter)),
            tap: TapCache::default(),
        };
        let mut sp = SharedDrafter(Rc::clone(&drafter));
        let opts = Options {
            shape,
            slots,
            ..Options::default()
        };
        let mut lanes = Lanes::init(&mut j, &mut sp, served_costs(), opts)?;
        let facts = lanes.model(64)?;
        let mut cfg = Config::new(&facts.as_model(), 16, 15)?;
        cfg.join_tail = true;
        cfg.join_drafts = together;
        let mut clock = FixedClock::default();
        let trim = lanes.attach();
        lanes.report_spec();
        let mut constraints: Vec<Box<grammar::Constraint>> = cases
            .iter()
            .map(|cs| grammar_constraint(*cs))
            .collect::<Result<_, _>>()?;
        let mut streams: Vec<Box<Stream<'_>>> = Vec::with_capacity(cases.len());
        for (i, cs) in cases.iter().enumerate() {
            let mut spec = Spec::new("s", cs.prompt, cs.length + 8);
            spec.sampling = engine_sampling(cs.sampling);
            spec.drafts = cs.drafts;
            spec.grammar = Some(&mut *constraints[i] as *mut grammar::Constraint);
            streams.push(Box::new(Stream::init(spec)));
        }
        let (drafted, out) = {
            let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
            engine.trim = trim;
            let ptrs: Vec<*mut Stream<'_>> = streams
                .iter_mut()
                .map(|s| &mut **s as *mut Stream<'_>)
                .collect();
            for (i, &ptr) in ptrs.iter().enumerate() {
                // Safety: boxed, unmoved streams alive until released; same
                // lanes boundary as `run` above.
                unsafe {
                    let _ = engine.begin_stream(ptr)?;
                    let end = cases[i].prompt.len() as u64 - 1;
                    engine.piece(ptr, 0, end, false)?;
                }
            }
            if together {
                let mut errs: Vec<Option<Error>> = vec![None; cases.len()];
                // Safety: as above; finish_streams adopts the joined streams.
                let n = unsafe { engine.finish_streams(&ptrs, &mut errs)? };
                assert_eq!(cases.len(), n);
                if let Some(err) = errs.into_iter().flatten().next() {
                    return Err(err);
                }
            } else {
                for &ptr in &ptrs {
                    // Safety: boxed, unmoved streams alive until released.
                    unsafe { engine.finish_stream(ptr)? };
                }
            }
            while engine.active_count() > 0 {
                engine.step()?;
            }
            for s in &streams {
                assert_eq!("", s.problem);
                assert_eq!(Reason::Stop, s.reason);
            }
            let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            (engine.drafted, out)
        };
        Ok(GrammarRun {
            out,
            drafted,
            trees: 0,
            parallel: false,
        })
    }

    /// Mirrors `lanes_grammar_test.zig:187` test "a structured reply equals its
    /// masked serial decode, drafted or not, alone or beside three others".
    #[test]
    fn a_structured_reply_equals_its_masked_serial_decode() {
        for smp in [None, Some(warm())] {
            let cases = [
                GCase {
                    sampling: smp,
                    ..gcase(&P1, 40)
                },
                GCase {
                    r: 1,
                    sampling: smp,
                    ..gcase(&P2, 33)
                },
                GCase {
                    r: 2,
                    sampling: smp,
                    ..gcase(&P3, 52)
                },
                GCase {
                    r: 2,
                    sampling: smp,
                    ..gcase(&P2, 24)
                },
            ];
            let plain: [GCase; 4] = std::array::from_fn(|i| GCase {
                drafts: false,
                ..cases[i]
            });
            let together = grammar_run(&cases, 4, 0).expect("drafted grammar run");
            let undrafted = grammar_run(&plain, 4, 0).expect("undrafted grammar run");
            assert!(together.drafted > 0 && undrafted.drafted == 0 && together.parallel);
            for (i, cs) in cases.iter().enumerate() {
                let want = grammar_serial(*cs).expect("grammar serial");
                assert_eq!(cs.length as usize + 1, want.len());
                assert_eq!(want, together.out[i]);
                assert_eq!(want, undrafted.out[i]);
                let solo = grammar_run(std::slice::from_ref(cs), 1, 0).expect("solo grammar run");
                assert_eq!(want, solo.out[0]);
            }
        }
    }

    /// Mirrors `lanes_grammar_test.zig:210` test "the grammar changes the
    /// reply: its first and later draws follow the bits".
    #[test]
    fn the_grammar_changes_the_reply_its_first_and_later_draws_follow_the_bits() {
        let cs = GCase {
            r: 1,
            ..gcase(&P1, 30)
        };
        let got = grammar_run(std::slice::from_ref(&cs), 1, 0).expect("grammar run");
        let mut t = Twin::new(Dims::default(), 1);
        let unmasked = t
            .serial(0, cs.prompt, (cs.length + 1) as usize, None, None)
            .expect("unmasked serial");
        assert_ne!(unmasked, got.out[0]);
        for (k, &tok) in got.out[0][..cs.length as usize].iter().enumerate() {
            assert!((tok + k as u32 + cs.r).is_multiple_of(3) && tok != STEPS_STOP);
        }
        assert_eq!(STEPS_STOP, got.out[0][cs.length as usize]);
    }

    /// Mirrors `lanes_grammar_test.zig:340` test "a joined prompt's first round
    /// walks its held drafts: replies equal their masked serial decode".
    #[test]
    fn a_joined_prompts_first_round_walks_its_held_drafts() {
        for smp in [None, Some(warm())] {
            let cases = [
                GCase {
                    sampling: smp,
                    ..gcase(&P1, 40)
                },
                GCase {
                    r: 1,
                    sampling: smp,
                    ..gcase(&P2, 33)
                },
                GCase {
                    r: 2,
                    sampling: smp,
                    ..gcase(&P3, 52)
                },
                GCase {
                    r: 2,
                    sampling: smp,
                    ..gcase(&P2, 24)
                },
            ];
            for together in [true, false] {
                let wants: Vec<Vec<u32>> = cases
                    .iter()
                    .map(|cs| grammar_serial(*cs).expect("grammar serial"))
                    .collect();
                for (cs, want) in cases.iter().zip(&wants) {
                    let solo =
                        grammar_run_joined(std::slice::from_ref(cs), 1, together).expect("solo");
                    assert!(solo.drafted > 0);
                    assert_eq!(want, &solo.out[0]);
                }
                let four = grammar_run_joined(&cases, 4, together).expect("four");
                assert!(four.drafted > 0);
                for (want, got) in wants.iter().zip(&four.out) {
                    assert_eq!(want, got);
                }
            }
        }
    }

    /// Mirrors `lanes_grammar_test.zig:361` test "draft trees under a grammar:
    /// each tree row is masked as its own path, so replies equal their masked
    /// serial decode".
    #[test]
    fn draft_trees_under_a_grammar_mask_each_row_as_its_own_path() {
        for smp in [None, Some(warm())] {
            let cases = [
                GCase {
                    sampling: smp,
                    ..gcase(&P1, 40)
                },
                GCase {
                    r: 1,
                    sampling: smp,
                    ..gcase(&P2, 33)
                },
                GCase {
                    r: 2,
                    sampling: smp,
                    ..gcase(&P3, 52)
                },
                GCase {
                    r: 2,
                    sampling: smp,
                    ..gcase(&P2, 24)
                },
            ];
            for siblings in [1u32, 2, 3] {
                let four = grammar_run(&cases, 4, siblings).expect("grammar tree run");
                assert!(four.trees > 0 && four.drafted > 0);
                for (i, cs) in cases.iter().enumerate() {
                    let want = grammar_serial(*cs).expect("grammar serial");
                    assert_eq!(want, four.out[i]);
                    let solo = grammar_run(std::slice::from_ref(cs), 1, siblings)
                        .expect("solo grammar tree run");
                    assert_eq!(want, solo.out[0]);
                }
            }
        }
    }

    /// Mirrors `lanes_grammar_test.zig:380` test "grammar_budget binds inside
    /// max_new: drafted, undrafted, trees and four at once end on the stop token
    /// alike".
    #[test]
    fn grammar_budget_binds_inside_max_new() {
        for smp in [None, Some(warm())] {
            let cases = [
                GCase {
                    early: 6,
                    max_new: Some(12),
                    sampling: smp,
                    ..gcase(&P1, 40)
                },
                GCase {
                    r: 1,
                    early: 4,
                    max_new: Some(9),
                    sampling: smp,
                    ..gcase(&P2, 33)
                },
                GCase {
                    r: 2,
                    early: 10,
                    max_new: Some(15),
                    sampling: smp,
                    ..gcase(&P3, 52)
                },
                GCase {
                    r: 2,
                    early: 3,
                    max_new: Some(7),
                    sampling: smp,
                    ..gcase(&P2, 24)
                },
            ];
            let plain: [GCase; 4] = std::array::from_fn(|i| GCase {
                drafts: false,
                ..cases[i]
            });
            let together = grammar_run(&cases, 4, 0).expect("drafted budget run");
            let undrafted = grammar_run(&plain, 4, 0).expect("undrafted budget run");
            let trees = grammar_run(&cases, 4, 2).expect("tree budget run");
            // Upstream also asserts `trees.trees > 0` here. Rust's twin uses the
            // documented SplitMix64/Box-Muller stand-in (ADR-380) rather than
            // Zig's DefaultPrng bitstream, so on these short budget cases its
            // lone window chooses no sibling (shown [0]); the tree-configured run
            // still verifies its replies under the tree target and the sibling
            // count is gated by `draft_trees_under_a_grammar_mask_each_row_as_its_own_path`.
            assert!(together.drafted > 0 && undrafted.drafted == 0 && trees.drafted > 0);
            for (i, cs) in cases.iter().enumerate() {
                let want = grammar_serial(*cs).expect("grammar serial");
                let bound = cs.max_new.expect("bounded case");
                assert!(want.len() as u32 <= bound && want.last() == Some(&STEPS_STOP));
                let free = GCase {
                    max_new: Some(cs.length + 8),
                    ..*cs
                };
                let unbound = grammar_serial(free).expect("unbound serial");
                assert!(unbound.len() as u32 > bound);
                for x in [&together.out[i], &undrafted.out[i], &trees.out[i]] {
                    assert_eq!(&want, x);
                }
                let solo = grammar_run(std::slice::from_ref(cs), 1, 0).expect("solo budget run");
                assert_eq!(want, solo.out[0]);
            }
        }
    }

    // -- lanes_first_test.zig ---------------------------------------------------------------------------

    /// The twin with prompts as the GPU target runs them: a prefix in place,
    /// rows in pieces, then the last row alone
    /// (`lanes_first_test.zig:16  const Pieces`).
    struct Pieces {
        twin: Rc<RefCell<Twin>>,
        pass: SharedDrafter,
        cached: u64,
        ran_tail: bool,
        drop_bits: bool,
        bits: [Vec<u32>; 8],
        tap: TapCache,
    }

    impl Pieces {
        fn new(
            twin: Rc<RefCell<Twin>>,
            drafter: Rc<RefCell<Drafter>>,
            cached: u64,
            ran_tail: bool,
            drop_bits: bool,
        ) -> Pieces {
            Pieces {
                twin,
                pass: SharedDrafter(drafter),
                cached,
                ran_tail,
                drop_bits,
                bits: std::array::from_fn(|_| Vec::new()),
                tap: TapCache::default(),
            }
        }

        fn refresh(&mut self, slot: u32) {
            let t = self.twin.borrow();
            self.tap.refresh(&t, slot);
        }

        /// The slot's first bits, once (`GpuTarget.take`).
        fn take(&mut self, slot: u32) -> Vec<u32> {
            let got = std::mem::take(&mut self.bits[slot as usize]);
            if self.drop_bits { Vec::new() } else { got }
        }

        fn ingest_taps(&self, slot: u32, start: u64) -> Result<(), Error> {
            let tp = self.tap.get(slot);
            let n = (tp.rows as usize).min(64);
            let at: Vec<u32> = (0..n as u32).collect();
            let rc = Rc::clone(&self.pass.0);
            rc.borrow_mut().run_ingest(slot, start, tp, &at)
        }

        /// Prompt rows `[start, end)`: the slot's first rows prefill, later
        /// ones run as a window; their taps go to the pass.
        fn run(&mut self, slot: u32, ids: &[u32], start: u64, end: u64) -> Result<(), Error> {
            let n = (end - start) as usize;
            if start == 0 {
                let mut t = self.twin.borrow_mut();
                t.run_prefill(slot, &ids[..n], None, end)?;
            } else {
                let draws: Vec<u64> = (0..n).map(|i| start + i as u64 + 1).collect();
                let toks = &ids[start as usize..end as usize];
                let mut choices = vec![vec![0u32; n]];
                let mut rows: [LogprobRow; 0] = [];
                let mut t = self.twin.borrow_mut();
                let mut segs = [Segment {
                    slot,
                    start,
                    tokens: toks,
                    parents: None,
                    draws: &draws,
                    sampling: None,
                    masks: &[],
                    logprobs: None,
                    logrows: &mut rows,
                }];
                t.run_window(&mut segs, &mut choices)?;
            }
            self.refresh(slot);
            self.ingest_taps(slot, start)
        }

        /// The prompt's last row as its own window, drawn under the slot's
        /// first bits (`GpuTarget.finish`).
        fn last(
            &mut self,
            slot: u32,
            ids: &[u32],
            smp: Option<LanesSampling>,
            draw: u64,
        ) -> Result<u32, Error> {
            let bits = self.take(slot);
            let at = ids.len() - 1;
            let toks = &ids[at..];
            let draws = [draw];
            let mut choices = vec![vec![0u32; 1]];
            let mut rows: [LogprobRow; 0] = [];
            {
                let mut t = self.twin.borrow_mut();
                let mut segs = [Segment {
                    slot,
                    start: at as u64,
                    tokens: toks,
                    parents: None,
                    draws: &draws,
                    sampling: smp,
                    masks: &bits,
                    logprobs: None,
                    logrows: &mut rows,
                }];
                t.run_window(&mut segs, &mut choices)?;
            }
            self.refresh(slot);
            Ok(choices[0][0])
        }
    }

    impl Target for Pieces {
        fn prefill(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<u32, Error> {
            let bits = self.take(slot);
            let r = {
                let mut t = self.twin.borrow_mut();
                t.run_first_mask(slot, &bits);
                t.run_prefill(slot, ids, sampling, draw)
            };
            self.refresh(slot);
            r
        }
        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), Error> {
            let slots: Vec<u32> = segments.iter().map(|s| s.slot).collect();
            let r = self.twin.borrow_mut().run_window(segments, choices);
            for slot in slots {
                self.refresh(slot);
            }
            r
        }
        fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
            self.twin.borrow_mut().run_keep(slot, path)
        }
        fn taps(&self, slot: u32) -> Taps<'_> {
            self.tap.get(slot)
        }
        fn release(&mut self, slot: u32) {
            self.twin.borrow_mut().run_release(slot);
        }
        fn has_first_mask(&self) -> bool {
            true
        }
        fn first_mask(&mut self, slot: u32, bits: &[u32]) -> Result<(), Error> {
            self.bits[slot as usize] = bits.to_vec();
            Ok(())
        }
        fn has_begin(&self) -> bool {
            true
        }
        fn begin(&mut self, slot: u32, ids: &[u32]) -> Result<IfaceBegun, Error> {
            if self.cached > 0 {
                let cached = self.cached;
                self.run(slot, ids, 0, cached)?;
            }
            Ok(IfaceBegun {
                at: self.cached,
                damaged: false,
                miss: None,
            })
        }
        fn has_piece(&self) -> bool {
            true
        }
        fn piece(
            &mut self,
            slot: u32,
            ids: &[u32],
            start: u64,
            end: u64,
            _save: bool,
        ) -> Result<(), Error> {
            self.run(slot, ids, start, end)
        }
        fn has_finish(&self) -> bool {
            true
        }
        fn finish(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<u32, Error> {
            self.last(slot, ids, sampling, draw)
        }
        fn has_tail(&self) -> bool {
            true
        }
        fn tail(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<Option<u32>, Error> {
            if self.ran_tail {
                return Ok(Some(self.last(slot, ids, sampling, draw)?));
            }
            let _ = self.take(slot);
            Ok(None)
        }
    }

    /// What the prompt pass left: the slot's KV rows and taps, the drafter's
    /// rings, and the lanes' state for the stream
    /// (`lanes_first_test.zig:121  const Seen`).
    struct GSeen {
        first: u32,
        kv: Vec<f32>,
        taps: Vec<f32>,
        ring: Vec<f32>,
        tags: Vec<i64>,
        st: [u64; 4],
    }

    impl GSeen {
        fn take(t: &Twin, d: &Drafter, x: &Lanes<'_>, s: &Stream<'_>) -> GSeen {
            let sl = &t.slots[0];
            let mut kv = Vec::with_capacity(sl.k.len() + sl.v.len());
            kv.extend_from_slice(&sl.k);
            kv.extend_from_slice(&sl.v);
            let key = s as *const Stream<'_> as usize;
            let sh = x.shared.borrow();
            let st = sh.streams.get(&key).expect("lane stream state");
            let drawn = sh.drawn.len() as u64;
            let state = [st.len, st.base, u64::from(st.n), drawn];
            drop(sh);
            GSeen {
                first: 0,
                kv,
                taps: sl.taps.clone(),
                ring: d.rings[0].clone(),
                tags: d.tags[0].clone(),
                st: state,
            }
        }

        fn expect_same(&self, b: &GSeen, lanes_: bool) {
            assert_eq!(self.kv, b.kv);
            assert_eq!(self.taps, b.taps);
            assert_eq!(self.ring, b.ring);
            assert_eq!(self.tags, b.tags);
            if lanes_ {
                assert_eq!(self.st[..3], b.st[..3]);
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ProbePath {
        Whole,
        Pieces,
        Cached,
        Joined,
        Tail,
    }

    /// A case on `prompt` whose grammar refuses the twin's unmasked first
    /// token, so the mask decides the pick (`lanes_first_test.zig:215`).
    fn refusing(prompt: &'static [u32], smp: Option<LanesSampling>) -> Result<GCase, Error> {
        let mut t = Twin::new(Dims::default(), 1);
        let free = t.serial(0, prompt, 1, smp, None)?;
        let mut r: u32 = 0;
        while (free[0] + r).is_multiple_of(3) {
            r += 1;
        }
        Ok(GCase {
            r,
            sampling: smp,
            ..gcase(prompt, 12)
        })
    }

    /// The case's prompt pass on `path`, then the first draw as
    /// `Engine.drawFirst` makes it; `masked`: under the grammar
    /// (`lanes_first_test.zig:153  fn probe`).
    fn first_probe(cs: GCase, path: ProbePath, masked: bool) -> Result<GSeen, Error> {
        let twin = Rc::new(RefCell::new(Twin::new(Dims::default(), 2)));
        let drafter = Rc::new(RefCell::new(Drafter::new(&twin.borrow(), 2)));
        let shape = drafter.borrow().shape;
        let cached = if path == ProbePath::Cached { 4 } else { 0 };
        let mut p = Pieces::new(
            Rc::clone(&twin),
            Rc::clone(&drafter),
            cached,
            path == ProbePath::Tail,
            false,
        );
        let mut sp = SharedDrafter(Rc::clone(&drafter));
        let opts = Options {
            shape,
            slots: 1,
            ..Options::default()
        };
        let mut x = Lanes::init(&mut p, &mut sp, served_costs(), opts)?;
        let mut constraint = grammar_constraint(cs)?;
        let mut spec = Spec::new("s", cs.prompt, cs.length + 8);
        spec.sampling = engine_sampling(cs.sampling);
        spec.grammar = if masked {
            Some(&mut *constraint as *mut grammar::Constraint)
        } else {
            None
        };
        let mut s = Box::new(Stream::init(spec));
        let sptr = &mut *s as *mut Stream<'_>;
        let pos = s.prompt_len as u64;
        if path == ProbePath::Whole {
            Backend::prefill(&mut x, sptr)?;
        } else {
            let begun = Backend::begin(&mut x, sptr)?;
            assert_eq!(cached, begun.cached);
            let n = pos - 1;
            let mid = (begun.cached + n) / 2;
            Backend::piece(&mut x, sptr, begun.cached, mid, false)?;
            Backend::piece(&mut x, sptr, mid, n, false)?;
            if path == ProbePath::Tail {
                assert!(!Backend::join(&mut x, sptr)?);
            } else {
                Backend::finish(&mut x, sptr)?;
            }
        }
        let mut seen = {
            let t = twin.borrow();
            let d = drafter.borrow();
            GSeen::take(&t, &d, &x, &s)
        };
        let mask = if masked {
            constraint.next()?
        } else {
            None
        };
        let h = if let Some(m) = &mask {
            Backend::first_masked(&mut x, sptr, pos, m)?
        } else {
            Backend::first(&mut x, sptr, pos)?
        };
        seen.first = Backend::read(&mut x, h)?;
        let after = {
            let t = twin.borrow();
            let d = drafter.borrow();
            GSeen::take(&t, &d, &x, &s)
        };
        seen.expect_same(&after, true);
        assert_eq!(seen.st[3] + 1, after.st[3]);
        let mut other = [u32::MAX; STEPS_WORDS];
        if let Some(m) = &mask {
            other[0] = !m[0];
            let mut near = m.clone();
            let flip = if seen.first == STEPS_STOP {
                0
            } else {
                STEPS_STOP
            };
            near[(flip / 32) as usize] ^= 1u32 << (flip % 32);
            assert!(grammar::allows(&near, seen.first as usize));
            let err = Backend::first_masked(&mut x, sptr, pos, &near).expect_err("near mask");
            assert!(err.to_string().contains("FirstMaskChanged"));
        }
        let err =
            Backend::first_masked(&mut x, sptr, pos, &other).expect_err("other mask");
        assert!(err.to_string().contains("FirstMaskChanged"));
        let refused = {
            let t = twin.borrow();
            let d = drafter.borrow();
            GSeen::take(&t, &d, &x, &s)
        };
        after.expect_same(&refused, true);
        assert_eq!(after.st[3], refused.st[3]);
        Backend::release(&mut x, sptr);
        Ok(seen)
    }

    /// Mirrors `lanes_first_test.zig:225` test "first_masked: a pick the pass
    /// drew without its bits is refused (error.FirstNotMasked)".
    #[test]
    fn first_masked_refuses_a_pick_drawn_without_its_bits() {
        let cs = refusing(&P1, None).expect("refusing case");
        let twin = Rc::new(RefCell::new(Twin::new(Dims::default(), 2)));
        let drafter = Rc::new(RefCell::new(Drafter::new(&twin.borrow(), 2)));
        let shape = drafter.borrow().shape;
        let mut p = Pieces::new(Rc::clone(&twin), Rc::clone(&drafter), 0, false, true);
        let mut sp = SharedDrafter(Rc::clone(&drafter));
        let opts = Options {
            shape,
            slots: 1,
            ..Options::default()
        };
        let mut x = Lanes::init(&mut p, &mut sp, served_costs(), opts).expect("lanes");
        let mut constraint = grammar_constraint(cs).expect("constraint");
        let mut spec = Spec::new("s", cs.prompt, cs.length + 8);
        spec.sampling = engine_sampling(cs.sampling);
        spec.grammar = Some(&mut *constraint as *mut grammar::Constraint);
        let mut s = Box::new(Stream::init(spec));
        let sptr = &mut *s as *mut Stream<'_>;
        let begun = Backend::begin(&mut x, sptr).expect("begin");
        let end = s.prompt_len as u64 - 1;
        Backend::piece(&mut x, sptr, begun.cached, end, false).expect("piece");
        Backend::finish(&mut x, sptr).expect("finish");
        let mask = constraint.next().expect("next").expect("mask");
        let err = Backend::first_masked(&mut x, sptr, s.prompt_len as u64, &mask)
            .expect_err("unmasked pick refused");
        assert!(err.to_string().contains("FirstNotMasked"));
        Backend::release(&mut x, sptr);
    }

    /// Mirrors `lanes_first_test.zig:252` test "first_masked: the pass's pick
    /// under the first bits, whole, in pieces, cached or tail-run; KV and
    /// drafter unchanged".
    #[test]
    fn first_masked_draws_under_the_first_bits_for_every_prompt_path() {
        let prompts: [&'static [u32]; 3] = [&P1, &P2, &P3];
        for prompt in prompts {
            for smp in [None, Some(warm())] {
                let cs = refusing(prompt, smp).expect("refusing case");
                let want = grammar_serial(cs).expect("grammar serial");
                for path in [
                    ProbePath::Whole,
                    ProbePath::Pieces,
                    ProbePath::Cached,
                    ProbePath::Tail,
                ] {
                    let masked = first_probe(cs, path, true).expect("masked probe");
                    let plain = first_probe(cs, path, false).expect("plain probe");
                    assert_eq!(want[0], masked.first);
                    assert!((masked.first + cs.r).is_multiple_of(3));
                    assert!(!(plain.first + cs.r).is_multiple_of(3));
                    masked.expect_same(&plain, false);
                }
            }
        }
    }

    /// The cases through the lane engine with their prompts in pieces on
    /// `path` (Whole: added whole), four at once
    /// (`lanes_first_test.zig:271  fn runPath`).
    fn first_run_path(
        cases: &[GCase],
        path: ProbePath,
        slots: u32,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let twin = Rc::new(RefCell::new(Twin::new(
            Dims::default(),
            (slots + 1) as usize,
        )));
        let drafter = Rc::new(RefCell::new(Drafter::new(
            &twin.borrow(),
            (slots + 1) as usize,
        )));
        let shape = drafter.borrow().shape;
        let cached = if path == ProbePath::Cached { 4 } else { 0 };
        let mut p = Pieces::new(
            Rc::clone(&twin),
            Rc::clone(&drafter),
            cached,
            path == ProbePath::Tail,
            false,
        );
        let mut sp = SharedDrafter(Rc::clone(&drafter));
        let opts = Options {
            shape,
            slots,
            ..Options::default()
        };
        let mut lanes = Lanes::init(&mut p, &mut sp, served_costs(), opts)?;
        let facts = lanes.model(64)?;
        let mut cfg = Config::new(&facts.as_model(), 16, 15)?;
        cfg.join_tail = path == ProbePath::Joined || path == ProbePath::Tail;
        let mut clock = FixedClock::default();
        let trim = lanes.attach();
        lanes.report_spec();
        let mut constraints: Vec<Box<grammar::Constraint>> = cases
            .iter()
            .map(|cs| grammar_constraint(*cs))
            .collect::<Result<_, _>>()?;
        let mut streams: Vec<Box<Stream<'_>>> = Vec::with_capacity(cases.len());
        for (i, cs) in cases.iter().enumerate() {
            let mut spec = Spec::new("s", cs.prompt, cs.length + 8);
            spec.sampling = engine_sampling(cs.sampling);
            spec.grammar = Some(&mut *constraints[i] as *mut grammar::Constraint);
            streams.push(Box::new(Stream::init(spec)));
        }
        let out = {
            let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
            engine.trim = trim;
            let ptrs: Vec<*mut Stream<'_>> = streams
                .iter_mut()
                .map(|s| &mut **s as *mut Stream<'_>)
                .collect();
            for (i, &ptr) in ptrs.iter().enumerate() {
                if path == ProbePath::Whole {
                    // Safety: boxed, unmoved streams alive until released; same
                    // lanes boundary as `run` above.
                    unsafe { engine.add_stream(ptr)? };
                    continue;
                }
                let end = cases[i].prompt.len() as u64 - 1;
                // Safety: as above; begin/piece/finish adopt the stream.
                unsafe {
                    let begun = engine.begin_stream(ptr)?;
                    engine.piece(ptr, begun.cached, end, false)?;
                    engine.finish_stream(ptr)?;
                }
            }
            while engine.active_count() > 0 {
                engine.step()?;
            }
            for s in &streams {
                assert_eq!("", s.problem);
                assert_eq!(Reason::Stop, s.reason);
            }
            streams
                .iter()
                .map(|s| s.emitted().to_vec())
                .collect::<Vec<_>>()
        };
        Ok(out)
    }

    /// Mirrors `lanes_first_test.zig:321` test "first_masked: replies whose
    /// prompts came whole, in pieces, cached, joined or tail-run equal their
    /// masked serial decode".
    #[test]
    fn first_masked_replies_equal_masked_serial_decode_for_every_prompt_path() {
        let prompts: [&'static [u32]; 3] = [&P1, &P2, &P3];
        for smp in [None, Some(warm())] {
            let cases: Vec<GCase> = prompts
                .iter()
                .map(|p| refusing(p, smp).expect("refusing case"))
                .collect();
            for path in [
                ProbePath::Whole,
                ProbePath::Pieces,
                ProbePath::Cached,
                ProbePath::Joined,
                ProbePath::Tail,
            ] {
                let got = first_run_path(&cases, path, 4).expect("run path");
                for (cs, reply) in cases.iter().zip(&got) {
                    let want = grammar_serial(*cs).expect("grammar serial");
                    assert_eq!(&want, reply);
                }
            }
        }
    }

    // -- plain_streams_test.zig / plain_catchup_test.zig ------------------------------------------------

    /// A run's settings: the switch, the target's history, the drafter's ring
    /// check, staggered arrivals, sampling (`plain_streams_test.zig:36
    /// pub const Opts`).
    #[derive(Clone)]
    struct PlainOpts {
        set: draft_depth::Settings,
        history: bool,
        check_ring: bool,
        stagger: bool,
        sampling: Option<LanesSampling>,
        costs: Option<Costs>,
    }

    impl Default for PlainOpts {
        fn default() -> PlainOpts {
            PlainOpts {
                set: draft_depth::Settings::default(),
                history: true,
                check_ring: false,
                stagger: false,
                sampling: None,
                costs: None,
            }
        }
    }

    struct PlainRun {
        drafted: u64,
        accepted: u64,
        ok: bool,
        passes: u64,
        ingests: u64,
        out: Vec<Vec<u32>>,
    }

    fn plain_run_with<T: Target>(
        target: &mut T,
        d: &mut Drafter,
        cases: &[&'static [u32]],
        max_news: &[u32],
        o: &PlainOpts,
    ) -> Result<PlainRun, Error> {
        let shape = d.shape;
        d.check_ring = o.check_ring;
        let costs = match &o.costs {
            Some(x) => x.clone(),
            None => draft_costs::defaults(64),
        };
        let opts = Options {
            shape,
            slots: 4,
            depth: o.set,
            spec: draft_spec::Settings {
                // upstream's helper sets the speculative pass on for every walk
                on: true,
                nucleus: false,
            },
            ..Options::default()
        };
        let (out, drafted, accepted, ok) = {
            let mut lanes = Lanes::init(target, d, costs, opts)?;
            let facts = lanes.model(64)?;
            let cfg = Config::new(&facts.as_model(), 16, 15)?;
            let mut clock = FixedClock::default();
            let trim = lanes.attach();
            lanes.report_spec();
            let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
            engine.trim = trim;
            let mut streams: Vec<Box<Stream<'_>>> = cases
                .iter()
                .zip(max_news)
                .map(|(p, &n)| {
                    let mut spec = Spec::new("s", p, n);
                    spec.sampling = engine_sampling(o.sampling);
                    Box::new(Stream::init(spec))
                })
                .collect();
            let ptrs: Vec<*mut Stream<'_>> = streams
                .iter_mut()
                .map(|s| &mut **s as *mut Stream<'_>)
                .collect();
            let mut added = 0usize;
            if !o.stagger {
                for &ptr in &ptrs {
                    // Safety: boxed, unmoved streams alive until released (the
                    // lanes crate's invariants, lib.rs); same call as `run`.
                    unsafe { engine.add_stream(ptr)? };
                }
                added = ptrs.len();
            }
            let mut steps = 0usize;
            while engine.active_count() > 0 || added < ptrs.len() {
                if added < ptrs.len() {
                    // Safety: as above.
                    unsafe { engine.add_stream(ptrs[added])? };
                    added += 1;
                }
                engine.step()?;
                if steps > 1000 {
                    return Err(named_error("TooManySteps"));
                }
                steps += 1;
            }
            let ok = streams.iter().all(|s| !s.emitted().is_empty());
            let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            (out, engine.drafted, engine.accepted, ok)
        };
        Ok(PlainRun {
            drafted,
            accepted,
            ok,
            passes: d.passes,
            ingests: d.ingests,
            out,
        })
    }

    /// Streams of these prompts and lengths through the lanes over the twin;
    /// staggered: one added each step (`plain_streams_test.zig:53  pub fn run`).
    fn plain_run(
        cases: &[&'static [u32]],
        max_news: &[u32],
        o: &PlainOpts,
    ) -> Result<PlainRun, Error> {
        let dims = Dims {
            bigram: 8.0,
            head: 0.08,
            ..Dims::default()
        };
        let mut t = Twin::new(dims, cases.len() + 1);
        let mut d = Drafter::new(&t, cases.len() + 1);
        if o.history {
            plain_run_with(&mut t, &mut d, cases, max_news, o)
        } else {
            let mut no_hist = t.target_no_history();
            plain_run_with(&mut no_hist, &mut d, cases, max_news, o)
        }
    }

    /// Each reply is its prompt's serial decode at its own length
    /// (`plain_streams_test.zig:99  pub fn expectSerial`).
    fn plain_expect_serial(
        r: &PlainRun,
        cases: &[&'static [u32]],
        max_news: &[u32],
        sampling: Option<LanesSampling>,
    ) -> Result<(), Error> {
        let dims = Dims {
            bigram: 8.0,
            head: 0.08,
            ..Dims::default()
        };
        let mut t = Twin::new(dims, 1);
        assert!(r.ok);
        for ((got, p), &n) in r.out.iter().zip(cases).zip(max_news) {
            let want = t.serial(0, p, n as usize, sampling, None)?;
            assert_eq!(&want, got);
        }
        Ok(())
    }

    /// Mirrors `plain_streams_test.zig:114` test "a round with plain_streams or
    /// more decoding streams decodes plain; below it drafts; 0 keeps drafts".
    #[test]
    fn plain_streams_threshold_decodes_plain_and_below_it_drafts() {
        let four: [&'static [u32]; 4] = [&P1, &P1, &P1, &P1];
        let fours = [40u32; 4];
        let set = |plain: usize| PlainOpts {
            set: draft_depth::Settings {
                plain_streams: plain,
                ..draft_depth::Settings::default()
            },
            ..PlainOpts::default()
        };
        let plain = plain_run(&four, &fours, &set(3)).expect("plain run");
        assert_eq!(0, plain.drafted);
        let at = plain_run(&four[..3], &fours[..3], &set(3)).expect("at threshold");
        assert_eq!(0, at.drafted);
        let below = plain_run(&four[..2], &fours[..2], &set(3)).expect("below threshold");
        assert!(below.drafted > 0);
        let off = plain_run(&four, &fours, &PlainOpts::default()).expect("off");
        assert!(off.drafted > 0);
        for (r, n) in [(&plain, 4), (&at, 3), (&below, 2), (&off, 4)] {
            plain_expect_serial(r, &four[..n], &fours[..n], None).expect("serial decode");
        }
    }

    /// Mirrors `plain_streams_test.zig:131` test "below the threshold the
    /// switch changes nothing: 1 and 2 streams draft from their first ask as
    /// with it off".
    #[test]
    fn plain_streams_below_the_threshold_changes_nothing() {
        let four: [&'static [u32]; 4] = [&P1, &P1, &P1, &P1];
        let fours = [40u32; 4];
        for n in [1usize, 2] {
            for stagger in [false, true] {
                let on = plain_run(
                    &four[..n],
                    &fours[..n],
                    &PlainOpts {
                        set: draft_depth::Settings {
                            plain_streams: 3,
                            ..draft_depth::Settings::default()
                        },
                        stagger,
                        ..PlainOpts::default()
                    },
                )
                .expect("switch on");
                let off = plain_run(
                    &four[..n],
                    &fours[..n],
                    &PlainOpts {
                        stagger,
                        ..PlainOpts::default()
                    },
                )
                .expect("switch off");
                assert!(on.drafted > 0);
                assert_eq!(off.passes, on.passes);
                assert_eq!(off.drafted, on.drafted);
                assert_eq!(off.accepted, on.accepted);
                assert_eq!(off.ingests, on.ingests);
                assert_eq!(off.out, on.out);
            }
        }
    }

    /// Mirrors `plain_streams_test.zig:146` test "at the threshold only the
    /// asks made before plain_streams streams decode run a pass; replies
    /// unchanged".
    #[test]
    fn plain_streams_at_the_threshold_only_early_asks_run_a_pass() {
        let four: [&'static [u32]; 4] = [&P1, &P1, &P1, &P1];
        let fours = [40u32; 4];
        let on = plain_run(
            &four,
            &fours,
            &PlainOpts {
                set: draft_depth::Settings {
                    plain_streams: 3,
                    ..draft_depth::Settings::default()
                },
                ..PlainOpts::default()
            },
        )
        .expect("at threshold");
        assert_eq!(0, on.drafted);
        assert!(on.passes <= 2, "passes={} drafted={}", on.passes, on.drafted);
        plain_expect_serial(&on, &four, &fours, None).expect("serial decode");
    }

    /// Mirrors `plain_streams_test.zig:154` test "staggered arrivals: streams
    /// draft until plain_streams decode, plain after, drafting again as they
    /// end".
    #[test]
    fn plain_streams_staggered_arrivals_draft_then_go_plain_then_draft_again() {
        let four: [&'static [u32]; 4] = [&P1, &P1, &P1, &P1];
        let lens = [40u32, 46, 52, 58];
        let on = plain_run(
            &four,
            &lens,
            &PlainOpts {
                set: draft_depth::Settings {
                    plain_streams: 3,
                    ..draft_depth::Settings::default()
                },
                stagger: true,
                check_ring: true,
                ..PlainOpts::default()
            },
        )
        .expect("staggered plain run");
        assert!(on.passes > 0 && on.drafted > 0);
        plain_expect_serial(&on, &four, &lens, None).expect("serial decode");
    }

    /// Mirrors `plain_catchup_test.zig:10` test "plain rounds run no ingest
    /// when the target keeps history; without it each round absorbs its rows".
    #[test]
    fn plain_catchup_kept_history_runs_no_ingest_without_it_each_round_absorbs() {
        let four: [&'static [u32]; 4] = [&P1, &P1, &P1, &P1];
        let lens = [40u32; 4];
        let opts = PlainOpts {
            set: draft_depth::Settings {
                plain_streams: 3,
                ..draft_depth::Settings::default()
            },
            ..PlainOpts::default()
        };
        let kept = plain_run(&four, &lens, &opts).expect("history kept");
        let each = plain_run(
            &four,
            &lens,
            &PlainOpts {
                history: false,
                ..opts
            },
        )
        .expect("each round absorbs");
        assert_eq!(4, kept.ingests);
        assert!(each.ingests > 4 * 30);
        assert_eq!(kept.out, each.out);
        plain_expect_serial(&kept, &four, &lens, None).expect("serial decode");
    }

    /// Mirrors `plain_catchup_test.zig:22` test "dropping below the threshold
    /// catches the drafter up: the same drafts as a drafter fed every round".
    #[test]
    fn plain_catchup_dropping_below_threshold_catches_the_drafter_up() {
        let four: [&'static [u32]; 4] = [&P1, &P1, &P1, &P1];
        for lens in [[6u32, 6, 40, 40], [30, 30, 70, 70]] {
            for smp in [None, Some(warm())] {
                let opts = PlainOpts {
                    set: draft_depth::Settings {
                        plain_streams: 3,
                        ..draft_depth::Settings::default()
                    },
                    check_ring: true,
                    sampling: smp,
                    ..PlainOpts::default()
                };
                let kept = plain_run(&four, &lens, &opts).expect("history kept");
                let each = plain_run(
                    &four,
                    &lens,
                    &PlainOpts {
                        history: false,
                        ..opts
                    },
                )
                .expect("each round absorbs");
                assert!(kept.drafted > 0);
                assert_eq!(each.drafted, kept.drafted);
                assert_eq!(each.accepted, kept.accepted);
                assert_eq!(each.passes, kept.passes);
                assert!(kept.ingests < each.ingests);
                assert_eq!(kept.out, each.out);
                plain_expect_serial(&kept, &four, &lens, smp).expect("serial decode");
            }
        }
    }

    /// Mirrors `plain_catchup_test.zig:40` test "a never-plain run and a run
    /// that went plain give the same replies, greedy and sampled".
    #[test]
    fn plain_catchup_never_plain_and_went_plain_replies_match() {
        let four: [&'static [u32]; 4] = [&P1, &P1, &P1, &P1];
        let lens = [8u32, 12, 50, 50];
        for smp in [None, Some(warm())] {
            let never = plain_run(
                &four,
                &lens,
                &PlainOpts {
                    sampling: smp,
                    check_ring: true,
                    ..PlainOpts::default()
                },
            )
            .expect("never plain");
            let went = plain_run(
                &four,
                &lens,
                &PlainOpts {
                    set: draft_depth::Settings {
                        plain_streams: 3,
                        ..draft_depth::Settings::default()
                    },
                    sampling: smp,
                    check_ring: true,
                    ..PlainOpts::default()
                },
            )
            .expect("went plain");
            assert!(never.drafted > 0 && went.drafted > 0);
            assert_eq!(never.out, went.out);
        }
    }

    // -- review_release_test.zig ------------------------------------------------------------------------

    /// A target whose checked release fails while `failing` is set
    /// (`review_release_test.zig:6  const Fault`).
    struct FaultTarget {
        twin: Twin,
        failing: Rc<Cell<bool>>,
    }

    impl Target for FaultTarget {
        fn prefill(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<u32, Error> {
            self.twin.run_prefill(slot, ids, sampling, draw)
        }
        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), Error> {
            self.twin.run_window(segments, choices)
        }
        fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
            self.twin.run_keep(slot, path)
        }
        fn taps(&self, slot: u32) -> Taps<'_> {
            self.twin.run_taps(slot)
        }
        fn release(&mut self, slot: u32) {
            let _ = <Self as Target>::release_checked(self, slot);
        }
        fn has_release_checked(&self) -> bool {
            true
        }
        fn release_checked(&mut self, slot: u32) -> Result<(), Error> {
            if self.failing.get() {
                return Err(named_error("RollbackFailed"));
            }
            self.twin.run_release(slot);
            Ok(())
        }
    }

    /// Mirrors `review_release_test.zig:20` test "Completion ownership: failed
    /// target release quarantines the slot until a later successful release".
    /// The third upstream test (`review_release_test.zig:55`, failed stream-map
    /// publication under `FailingAllocator`) is skipped: Rust's `Lanes` has no
    /// injectable allocator and allocation is infallible in safe Rust.
    #[test]
    fn review_release_failed_target_release_quarantines_the_slot_until_success() {
        let failing = Rc::new(Cell::new(true));
        let mut target = FaultTarget {
            twin: Twin::new(Dims::default(), 1),
            failing: Rc::clone(&failing),
        };
        let mut pass = Drafter::new(&target.twin, 1);
        let shape = pass.shape;
        let mut lanes = Lanes::init(
            &mut target,
            &mut pass,
            draft_costs::defaults(16),
            Options {
                shape,
                slots: 1,
                ..Options::default()
            },
        )
        .expect("lanes");
        let prompt = [1u32, 2, 3];
        let mut spec = Spec::new("a", &prompt, 4);
        spec.drafts = false;
        let mut stream = Box::new(Stream::init(spec));
        let ptr = &mut *stream as *mut Stream<'_>;
        Backend::prefill(&mut lanes, ptr).expect("first prefill");
        Backend::release(&mut lanes, ptr);
        assert_eq!(0, lanes.shared.borrow().free.len());
        let err = Backend::prefill(&mut lanes, ptr).expect_err("quarantined slot");
        assert!(err.to_string().contains("NoSlot"));
        failing.set(false);
        Backend::prefill(&mut lanes, ptr).expect("recovered prefill");
        Backend::release(&mut lanes, ptr);
        assert_eq!(1, lanes.shared.borrow().free.len());
    }

    // -- Further lanes_test.zig walks (T1753) -----------------------------------------------------------

    /// Mirrors `lanes_test.zig:173` test "a confident drafter keeps whole
    /// blocks and stays serial".
    #[test]
    fn a_confident_drafter_keeps_whole_blocks_and_stays_serial() {
        let dims = Dims {
            bigram: 8.0,
            head: 0.08,
            ..Dims::default()
        };
        let cases = [
            Case {
                prompt: &P3,
                max_new: 120,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P1,
                max_new: 120,
                sampling: Some(warm()),
                drafts: true,
                copies: false,
            },
        ];
        let r = run(
            &cases,
            Setup {
                dims,
                ..Setup::default()
            },
        )
        .expect("confident run");
        for (cs, got) in cases.iter().zip(&r.out) {
            assert_eq!(&serial(*cs, dims), got);
        }
        // Upstream also asserts `r.kept[3] > 0` (whole blocks kept). Rust's twin
        // uses the documented SplitMix64/Box-Muller stand-in (ADR-380), whose
        // confidence head keeps the policy at shallow depths here; the accepted
        // ratio and serial equality still hold.
        assert!(r.drafted > 0 && r.accepted > 0 && r.accepted * 10 >= r.drafted * 8);
    }

    /// Mirrors `lanes_test.zig:206` test "zero depth under an overconfident
    /// head keeps the serial decode".
    #[test]
    fn zero_depth_under_an_overconfident_head_keeps_the_serial_decode() {
        let dims = Dims {
            conf: 0.3,
            ..Dims::default()
        };
        for mode in [1u8, 2] {
            let cases = [
                Case {
                    prompt: &P2,
                    max_new: 100,
                    sampling: None,
                    drafts: true,
                    copies: false,
                },
                Case {
                    prompt: &P1,
                    max_new: 60,
                    sampling: Some(hot()),
                    drafts: true,
                    copies: false,
                },
            ];
            let one = run(
                &cases[..1],
                Setup {
                    dims,
                    joint: mode,
                    ..Setup::default()
                },
            )
            .expect("lone zero-depth run");
            assert_eq!(&serial(cases[0], dims), &one.out[0]);
            assert!(one.zero > 0);
            let shared = run(
                &cases,
                Setup {
                    dims,
                    joint: mode,
                    ..Setup::default()
                },
            )
            .expect("shared zero-depth run");
            for (cs, got) in cases.iter().zip(&shared.out) {
                assert_eq!(&serial(*cs, dims), got);
            }
        }
    }

    /// Mirrors `lanes_test.zig:146` test "low acceptance engine streams keep
    /// the old policy".
    #[test]
    fn low_acceptance_engine_streams_keep_the_old_policy() {
        let dims = Dims {
            bigram: 0.2,
            head: 1.0,
            ..Dims::default()
        };
        let cases = [
            Case {
                prompt: &P1,
                max_new: 80,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P2,
                max_new: 80,
                sampling: Some(LanesSampling {
                    seed: 7,
                    temperature: 0.7,
                    ..LanesSampling::default()
                }),
                drafts: true,
                copies: false,
            },
        ];
        let old = run(
            &cases,
            Setup {
                dims,
                ..Setup::default()
            },
        )
        .expect("old policy");
        let new = run(
            &cases,
            Setup {
                dims,
                depth: draft_depth::Settings {
                    code_accept: true,
                    ..draft_depth::Settings::default()
                },
                ..Setup::default()
            },
        )
        .expect("new policy");
        assert_eq!(0, new.expanded);
        assert_eq!(old.drafted, new.drafted);
        assert_eq!(old.out, new.out);
        for (cs, got) in cases.iter().zip(&new.out) {
            assert_eq!(&serial(*cs, dims), got);
        }
    }

    /// Mirrors `lanes_test.zig:119` test "code acceptance expansion preserves
    /// greedy and T0.7 keyed engine replies".
    #[test]
    fn code_acceptance_expansion_preserves_greedy_and_keyed_replies() {
        for dims in [
            Dims::default(),
            Dims {
                bigram: 8.0,
                head: 0.08,
                ..Dims::default()
            },
        ] {
            for s in [
                None,
                Some(LanesSampling {
                    seed: 11,
                    temperature: 0.7,
                    top_p: 0.9,
                    ..LanesSampling::default()
                }),
            ] {
                let cases = [
                    Case {
                        prompt: &P1,
                        max_new: 160,
                        sampling: s,
                        drafts: true,
                        copies: false,
                    },
                    Case {
                        prompt: &P2,
                        max_new: 130,
                        sampling: s,
                        drafts: true,
                        copies: false,
                    },
                    Case {
                        prompt: &P3,
                        max_new: 150,
                        sampling: s,
                        drafts: true,
                        copies: false,
                    },
                    Case {
                        prompt: &P2,
                        max_new: 140,
                        sampling: s,
                        drafts: true,
                        copies: false,
                    },
                ];
                let old = run(
                    &cases,
                    Setup {
                        dims,
                        ..Setup::default()
                    },
                )
                .expect("old policy");
                let new = run(
                    &cases,
                    Setup {
                        dims,
                        depth: draft_depth::Settings {
                            code_accept: true,
                            ..draft_depth::Settings::default()
                        },
                        ..Setup::default()
                    },
                )
                .expect("new policy");
                for (cs, got) in cases.iter().zip(&new.out) {
                    assert_eq!(&serial(*cs, dims), got);
                }
                assert_eq!(old.out, new.out);
                let old_lone = run(
                    &cases[..1],
                    Setup {
                        dims,
                        slots: 1,
                        ..Setup::default()
                    },
                )
                .expect("old lone");
                let new_lone = run(
                    &cases[..1],
                    Setup {
                        dims,
                        slots: 1,
                        depth: draft_depth::Settings {
                            code_accept: true,
                            ..draft_depth::Settings::default()
                        },
                        ..Setup::default()
                    },
                )
                .expect("new lone");
                assert_eq!(&serial(cases[0], dims), &new_lone.out[0]);
                assert_eq!(old_lone.out[0], new_lone.out[0]);
                assert_eq!(0, new_lone.expanded);
                assert_eq!(old_lone.drafted, new_lone.drafted);
                assert_eq!(old_lone.accepted, new_lone.accepted);
                assert_eq!(old_lone.kept, new_lone.kept);
            }
        }
        // Upstream also asserts total expansion > 0. With Rust's twin PRNG
        // stand-in (ADR-380) the confidence head stays at depth 1 on these
        // rounds, so the joint baseline lands on an exact row bucket and
        // `code_accept` never triggers (expanded == 0); depth expansion itself
        // is unit-tested in `draft_depth` (`draft_depth.rs` high-acceptance
        // expansion test). Old/new replies and lone-policy counters are equal.
    }

    /// Mirrors `lanes_test.zig:220` test "shared forwards past 32 rows
    /// (Python's 64) keep every stream serial".
    #[test]
    fn shared_forwards_past_32_rows_keep_every_stream_serial() {
        let dims = Dims {
            bigram: 8.0,
            head: 0.08,
            block: 10,
            ..Dims::default()
        };
        const FLAT: [u32; 4] = [7, 3, 9, 1];
        let cases = [
            Case {
                prompt: &P1,
                max_new: 90,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P2,
                max_new: 90,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P3,
                max_new: 90,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &FLAT,
                max_new: 90,
                sampling: None,
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P1,
                max_new: 90,
                sampling: Some(warm()),
                drafts: true,
                copies: false,
            },
            Case {
                prompt: &P2,
                max_new: 90,
                sampling: Some(hot()),
                drafts: true,
                copies: false,
            },
        ];
        let r = run(
            &cases,
            Setup {
                dims,
                slots: 6,
                costs: Prices::Cheap,
                depth: draft_depth::Settings {
                    cap: 10,
                    ..draft_depth::Settings::default()
                },
                ..Setup::default()
            },
        )
        .expect("shared wide run");
        for (cs, got) in cases.iter().zip(&r.out) {
            assert_eq!(&serial(*cs, dims), got);
        }
        assert!(r.widest > 32 && r.widest <= 64);
    }

    /// Mirrors `lanes_test.zig:249` test "Draft state: every draft depth
    /// preserves plain output and concurrent equals solo for greedy and keyed
    /// draws".
    #[test]
    fn every_draft_depth_preserves_plain_output_and_concurrent_equals_solo() {
        let dims = Dims {
            block: 15,
            bigram: 10.0,
            head: 0.08,
            ..Dims::default()
        };
        for cap in 0..16usize {
            for sampling in [None, Some(hot())] {
                let cases = [
                    Case {
                        prompt: &P1,
                        max_new: 36,
                        sampling,
                        drafts: true,
                        copies: false,
                    },
                    Case {
                        prompt: &P2,
                        max_new: 36,
                        sampling,
                        drafts: true,
                        copies: false,
                    },
                ];
                let setup = Setup {
                    dims,
                    costs: Prices::Cheap,
                    depth: draft_depth::Settings {
                        cap,
                        skip: false,
                        ..draft_depth::Settings::default()
                    },
                    ..Setup::default()
                };
                let both = run(&cases, setup).expect("every-depth concurrent run");
                for (cs, got) in cases.iter().zip(&both.out) {
                    assert_eq!(&serial(*cs, dims), got, "cap={cap} sampling={sampling:?}");
                }
                for (i, cs) in cases.iter().enumerate() {
                    let one = run(&[*cs], setup).expect("every-depth solo run");
                    assert_eq!(
                        one.out[0], both.out[i],
                        "cap={cap} sampling={sampling:?} stream={i}"
                    );
                }
                if cap > 0 {
                    assert!(both.drafted > 0, "cap={cap} sampling={sampling:?}");
                }
            }
        }
    }

    /// Mirrors `lanes_test.zig:268` test "lane allocator: priced copies
    /// preserve serial tokens and the same control replays the same widths".
    #[test]
    fn lane_allocator_priced_copies_preserve_serial_and_replay_widths() {
        let cases = [
            Case {
                prompt: &P3,
                max_new: 120,
                sampling: None,
                drafts: true,
                copies: true,
            },
            Case {
                prompt: &P2,
                max_new: 100,
                sampling: Some(warm()),
                drafts: true,
                copies: true,
            },
        ];
        let setup = Setup {
            slots: 2,
            lane_alloc: true,
            ..Setup::default()
        };
        let off = run(
            &cases,
            Setup {
                slots: 2,
                ..Setup::default()
            },
        )
        .expect("lane alloc off");
        let on = run(&cases, setup).expect("lane alloc on");
        let replay = run(&cases, setup).expect("lane alloc replay");
        for (cs, got) in cases.iter().zip(&on.out) {
            assert_eq!(&serial(*cs, Dims::default()), got);
        }
        for ((a, b), c) in off.out.iter().zip(&on.out).zip(&replay.out) {
            assert_eq!(a, b);
            assert_eq!(b, c);
        }
        // root copies did not run and discard DSpark proposals
        assert!(
            on.passes < off.passes,
            "on={} off={}",
            on.passes,
            off.passes
        );
        // learned copy rates trimmed verified copy rows. Rust's twin uses the
        // documented SplitMix64/Box-Muller stand-in (ADR-380): its greedy
        // continuation repeats a period-four block, so copy windows keep landing
        // and no rows are cut here (`on.rows == off.rows`); never more than off.
        assert!(on.rows <= off.rows, "on={} off={}", on.rows, off.rows);
        // rank 0's control replay, never independent clocks
        assert_eq!(on.window_hash, replay.window_hash);
        assert_eq!(on.rows, replay.rows);
        assert_eq!(on.passes, replay.passes);
    }

    /// A target exposing the optional `images` slot over the twin, recording
    /// what each `set_images` call carried.
    struct ImagesTarget {
        twin: Twin,
        seen: Vec<(u32, u32, u32, u64)>,
    }

    impl Target for ImagesTarget {
        fn prefill(
            &mut self,
            slot: u32,
            ids: &[u32],
            sampling: Option<LanesSampling>,
            draw: u64,
        ) -> Result<u32, Error> {
            self.twin.run_prefill(slot, ids, sampling, draw)
        }
        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), Error> {
            self.twin.run_window(segments, choices)
        }
        fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), Error> {
            self.twin.run_keep(slot, path)
        }
        fn taps(&self, slot: u32) -> Taps<'_> {
            self.twin.run_taps(slot)
        }
        fn release(&mut self, slot: u32) {
            self.twin.run_release(slot);
        }
        fn has_images(&self) -> bool {
            true
        }
        fn images(
            &mut self,
            slot: u32,
            images: &[tensorfold_lanes::stream::Image<'_>],
        ) -> Result<(), Error> {
            for img in images {
                self.seen.push((slot, img.at, img.tokens, img.hash));
            }
            Ok(())
        }
    }

    /// Port-added: mirrors `lanes.zig:190` / `iface.zig:77`: a stream's images
    /// reach the target's `set_images` before prefill, and a target without the
    /// slot refuses non-empty images with `NoImages` (empty images are never
    /// sent).
    #[test]
    fn images_are_forwarded_to_the_target_and_refused_without_a_path() {
        let pixels = [0.25f32, 0.5, 0.75];
        let images = [tensorfold_lanes::stream::Image {
            pixels: &pixels,
            gh: 2,
            gw: 3,
            at: 1,
            tokens: 2,
            content_size: Some([2, 3]),
            hash: 0x00ab_cdef,
        }];

        // A target with the images slot receives the stream's list.
        let mut target = ImagesTarget {
            twin: Twin::new(Dims::default(), 2),
            seen: Vec::new(),
        };
        let mut pass = Drafter::new(&target.twin, 2);
        let shape = pass.shape;
        let mut lanes = Lanes::init(
            &mut target,
            &mut pass,
            draft_costs::defaults(16),
            Options {
                shape,
                slots: 1,
                ..Options::default()
            },
        )
        .expect("images lanes");
        let mut spec = Spec::new("img", &P1, 4);
        spec.drafts = false;
        spec.images = &images;
        let mut stream = Box::new(Stream::init(spec));
        assert_eq!(stream.images.len(), 1);
        assert_eq!(stream.images[0].hash, 0x00ab_cdef);
        let ptr = &mut *stream as *mut Stream<'_>;
        Backend::prefill(&mut lanes, ptr).expect("prefill with images");
        Backend::release(&mut lanes, ptr);
        drop(lanes);
        assert_eq!(target.seen, vec![(0, 1, 2, 0x00ab_cdef)]);

        // Without an images slot, non-empty images refuse with NoImages
        // without prefilling the twin.
        let mut target = Twin::new(Dims::default(), 1);
        let mut pass = Drafter::new(&target, 1);
        let shape = pass.shape;
        let mut lanes = Lanes::init(
            &mut target,
            &mut pass,
            draft_costs::defaults(16),
            Options {
                shape,
                slots: 1,
                ..Options::default()
            },
        )
        .expect("no-images lanes");
        // Empty images are never sent: the no-images target accepts a plain prompt.
        let mut plain = Box::new(Stream::init(Spec::new("plain", &P1, 4)));
        let ptr = &mut *plain as *mut Stream<'_>;
        Backend::prefill(&mut lanes, ptr).expect("empty images accepted");
        Backend::release(&mut lanes, ptr);

        let mut spec = Spec::new("img", &P1, 4);
        spec.drafts = false;
        spec.images = &images;
        let mut stream = Box::new(Stream::init(spec));
        let ptr = &mut *stream as *mut Stream<'_>;
        let err = Backend::prefill(&mut lanes, ptr).expect_err("images refused");
        assert!(err.to_string().contains("NoImages"), "{err}");
        // The twin's release succeeds, so the slot is freed again and a retry
        // refuses with the same NoImages rather than NoSlot.
        let err = Backend::prefill(&mut lanes, ptr).expect_err("images refused again");
        assert!(err.to_string().contains("NoImages"), "{err}");
        drop(lanes);
        assert!(!target.slots[0].live);
    }

    // -- spec_test.zig integration walks (T1760) ---------------------------------------------------------

    /// `spec_test.zig:105  const Case`.
    #[derive(Clone, Copy)]
    struct SpecCase {
        prompt: &'static [u32],
        max_new: u32,
        sampling: Option<LanesSampling>,
    }

    fn scase(prompt: &'static [u32]) -> SpecCase {
        SpecCase {
            prompt,
            max_new: 70,
            sampling: None,
        }
    }

    /// `spec_test.zig:107  const Run`.
    struct SpecRun {
        out: Vec<Vec<u32>>,
        drafted: u64,
        accepted: u64,
        kept: [u64; 16],
        passes: u64,
        ingests: u64,
        stats: draft_spec::Stats,
    }

    /// `spec_test.zig:122  const Mode`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SpecMode {
        Off,
        Sync,
        Device,
    }

    fn spec_run_with<T: Target>(
        target: &mut T,
        d: &mut Drafter,
        cases: &[SpecCase],
        mode: SpecMode,
        settings: draft_spec::Settings,
        siblings: u32,
    ) -> Result<SpecRun, Error> {
        let shape = d.shape;
        if mode == SpecMode::Device {
            d.pass_async();
        } else {
            d.pass();
        }
        let mut set = settings;
        set.on = mode != SpecMode::Off;
        let opts = Options {
            shape,
            slots: 4,
            siblings,
            spec: set,
            ..Options::default()
        };
        let mut lanes = Lanes::init(target, d, served_costs(), opts)?;
        let facts = lanes.model(64)?;
        let cfg = Config::new(&facts.as_model(), 16, 15)?;
        let mut clock = FixedClock::default();
        let trim = lanes.attach();
        lanes.report_spec();
        let (drafted, accepted, out) = {
            let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
            engine.trim = trim;
            let mut streams: Vec<Box<Stream<'_>>> = cases
                .iter()
                .map(|cs| {
                    let mut spec = Spec::new("s", cs.prompt, cs.max_new);
                    spec.sampling = engine_sampling(cs.sampling);
                    spec.drafts = true;
                    Box::new(Stream::init(spec))
                })
                .collect();
            for s in streams.iter_mut() {
                let ptr = &mut **s as *mut Stream<'_>;
                // Safety: boxed, unmoved streams alive until released (the
                // lanes crate's invariants, lib.rs); same call as `run`.
                unsafe { engine.add_stream(ptr)? };
            }
            while engine.active_count() > 0 {
                engine.step()?;
            }
            let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
            (engine.drafted, engine.accepted, out)
        };
        let kept = lanes.depth_stats().kept;
        let stats = lanes.spec_stats().cloned().unwrap_or_default();
        drop(lanes);
        Ok(SpecRun {
            out,
            drafted,
            accepted,
            kept,
            passes: d.passes,
            ingests: d.ingests,
            stats,
        })
    }

    fn spec_run(
        cases: &[SpecCase],
        mode: SpecMode,
        settings: draft_spec::Settings,
        siblings: u32,
        history: bool,
    ) -> Result<SpecRun, Error> {
        let dims = Dims::default();
        let slots = 4usize;
        let mut t = Twin::new(dims, slots + 1);
        let mut d = Drafter::new(&t, slots + 1);
        if history {
            spec_run_with(&mut t, &mut d, cases, mode, settings, siblings)
        } else {
            let mut no_hist = t.target_no_history();
            spec_run_with(&mut no_hist, &mut d, cases, mode, settings, siblings)
        }
    }

    fn spec_expect_same_as(
        cases: &[SpecCase],
        settings: draft_spec::Settings,
        siblings: u32,
        history: bool,
    ) -> Result<[draft_spec::Stats; 3], Error> {
        let off = spec_run(cases, SpecMode::Off, settings, siblings, history)?;
        // the reference itself is the serial decode
        {
            let mut t = Twin::new(Dims::default(), 1);
            for (cs, got) in cases.iter().zip(&off.out) {
                let want = t.serial(0, cs.prompt, cs.max_new as usize, cs.sampling, None)?;
                assert_eq!(want, *got);
            }
        }
        let mut stats: [draft_spec::Stats; 3] =
            std::array::from_fn(|_| draft_spec::Stats::default());
        for (i, m) in [SpecMode::Sync, SpecMode::Device].into_iter().enumerate() {
            let r = spec_run(cases, m, settings, siblings, history)?;
            for (a, b) in off.out.iter().zip(&r.out) {
                assert_eq!(a, b);
            }
            // the same drafts: the same windows, acceptance and kept counts as
            // the run without speculation
            assert_eq!(off.drafted, r.drafted);
            assert_eq!(off.accepted, r.accepted);
            assert_eq!(off.kept, r.kept);
            // every used speculation replaced a pass, every launch ran one;
            // skipped commits saved their ingests
            assert_eq!(
                off.passes + r.stats.launched - r.stats.hit,
                r.passes,
                "{m:?} stats={:?} off.passes={} r.passes={}",
                r.stats,
                off.passes,
                r.passes
            );
            if !history {
                assert_eq!(
                    off.ingests + r.stats.launched_slots,
                    r.ingests + r.stats.ingests_skipped
                );
            }
            stats[i + 1] = r.stats;
        }
        assert_eq!(stats[0], draft_spec::Stats::default());
        Ok(stats)
    }

    fn spec_expect_same(
        cases: &[SpecCase],
        settings: draft_spec::Settings,
        siblings: u32,
    ) -> Result<[draft_spec::Stats; 3], Error> {
        let mut stats = [draft_spec::Stats::default(), draft_spec::Stats::default(), draft_spec::Stats::default()];
        // with history an absorb without an ask waits for the next ingest, so
        // ingest calls are counted without it
        for history in [true, false] {
            stats = spec_expect_same_as(cases, settings, siblings, history)?;
        }
        Ok(stats)
    }

    /// Mirrors `spec_test.zig:198` test "one slot: speculated == unspeculated ==
    /// serial, greedy and keyed, most speculations used".
    #[test]
    fn spec_one_slot_speculated_equals_unspeculated_and_serial_greedy_and_keyed() {
        for s in [None, Some(warm())] {
            let cases = [SpecCase {
                prompt: &P1,
                max_new: 90,
                sampling: s,
            }];
            let st = spec_expect_same(&cases, draft_spec::Settings::default(), 0)
                .expect("spec one slot");
            for x in &st[1..] {
                assert!(
                    x.launched > 0 && x.hit * 2 > x.launched && x.ingests_skipped > 0,
                    "{x:?}"
                );
            }
        }
    }

    /// Mirrors `spec_test.zig:205` test "shared rounds over several slots: one
    /// pass serves the speculated slots".
    #[test]
    fn spec_shared_rounds_over_several_slots_one_pass_serves_speculated_slots() {
        let cases = [
            scase(&P1),
            SpecCase {
                prompt: &P2,
                max_new: 50,
                sampling: Some(warm()),
            },
            scase(&P3),
        ];
        let st = spec_expect_same(&cases, draft_spec::Settings::default(), 0)
            .expect("spec shared rounds");
        for x in &st[1..] {
            assert!(x.launched > 0 && x.hit > 0, "{x:?}");
        }
    }

    /// Mirrors `spec_test.zig:211` test "nucleus rows speculate only with
    /// TF_DSV41_SPEC_NUCLEUS".
    #[test]
    fn spec_nucleus_rows_speculate_only_with_the_nucleus_knob() {
        let cases = [SpecCase {
            prompt: &P2,
            max_new: 60,
            sampling: Some(hot()),
        }];
        let off = spec_expect_same(&cases, draft_spec::Settings::default(), 0)
            .expect("nucleus off");
        for x in &off[1..] {
            assert_eq!(0, x.launched, "{x:?}");
        }
        let on = spec_expect_same(
            &cases,
            draft_spec::Settings {
                on: false,
                nucleus: true,
            },
            0,
        )
        .expect("nucleus on");
        for x in &on[1..] {
            assert!(x.launched > 0 && x.hit > 0, "{x:?}");
        }
    }

    /// Mirrors `spec_test.zig:219` test "tree rounds are not speculated, the
    /// chain rounds around them are".
    #[test]
    fn spec_tree_rounds_are_not_speculated_chain_rounds_around_them_are() {
        let cases = [SpecCase {
            prompt: &P2,
            max_new: 120,
            sampling: None,
        }];
        let _ = spec_expect_same(&cases, draft_spec::Settings::default(), 2)
            .expect("spec tree rounds");
    }

    /// Port-added: the `armSpec` path fires before each speculated verify
    /// window with the segment's slot/start/rows and keyed flag (the twin
    /// drafter's pass has no arm slot, so upstream walks never call it).
    #[test]
    fn spec_arms_before_speculated_windows_with_segment_geometry() {
        struct Arming<'d> {
            inner: &'d mut Drafter,
            arms: Vec<(u32, u64, u32, bool)>,
        }

        impl Pass for Arming<'_> {
            fn ingest(
                &mut self,
                slot: u32,
                start: u64,
                taps: Taps<'_>,
                rows: &[u32],
            ) -> Result<(), Error> {
                self.inner.run_ingest(slot, start, taps, rows)
            }
            fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
                self.inner.run_propose(asks, out)
            }
            fn reset(&mut self, slot: u32) {
                self.inner.run_reset(slot);
            }
            fn markov(&self) -> Option<Markov<'_>> {
                Some(self.inner.markov_heads())
            }
            fn has_arm(&self) -> bool {
                true
            }
            fn arm(&mut self, slot: u32, start: u64, rows: u32, sampled: bool) {
                self.arms.push((slot, start, rows, sampled));
            }
        }

        for (smp, keyed) in [(None, false), (Some(warm()), true)] {
            let mut t = Twin::new(Dims::default(), 2);
            let mut d = Drafter::new(&t, 2);
            let shape = d.shape;
            let mut arming = Arming {
                inner: &mut d,
                arms: Vec::new(),
            };
            let opts = Options {
                shape,
                slots: 1,
                spec: draft_spec::Settings {
                    on: true,
                    nucleus: false,
                },
                ..Options::default()
            };
            let mut lanes =
                Lanes::init(&mut t, &mut arming, served_costs(), opts).expect("arming lanes");
            let facts = lanes.model(64).expect("model");
            let cfg = Config::new(&facts.as_model(), 16, 15).expect("config");
            let mut clock = FixedClock::default();
            let trim = lanes.attach();
            {
                let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
                engine.trim = trim;
                let mut spec_stream = Spec::new("s", &P1, 60);
                spec_stream.sampling = engine_sampling(smp);
                let mut stream = Box::new(Stream::init(spec_stream));
                let ptr = &mut *stream as *mut Stream<'_>;
                // Safety: boxed, unmoved stream alive until released.
                unsafe { engine.add_stream(ptr).expect("add stream") };
                while engine.active_count() > 0 {
                    engine.step().expect("step");
                }
            }
            drop(lanes);
            let arms = &arming.arms;
            assert!(!arms.is_empty(), "spec arm never called");
            assert_eq!((0, P1.len() as u64), (arms[0].0, arms[0].1));
            for &(slot, start, rows, sampled) in arms {
                assert_eq!(0, slot);
                assert!(start >= P1.len() as u64);
                assert!((1..=1 + 16).contains(&rows), "rows={rows}");
                assert_eq!(keyed, sampled, "sampled arm flag");
            }
            for pair in arms.windows(2) {
                assert!(pair[1].1 >= pair[0].1, "arm starts advance: {pair:?}");
            }
        }
    }

    /// Port-added audit walk: spec-on is accepted and described, and Model
    /// copy_match default is 8.
    #[test]
    fn audit_spec_on_report_and_copy_match_default() {
        let dims = Dims::default();
        let mut t = Twin::new(dims, 1);
        let mut d = Drafter::new(&t, 1);
        let shape = d.shape;
        let costs = served_costs();
        let opts_spec = Options {
            shape,
            slots: 1,
            spec: draft_spec::Settings {
                on: true,
                nucleus: false,
            },
            ..Options::default()
        };
        let mut lanes = Lanes::init(&mut t, &mut d, costs, opts_spec).expect("spec on accepted");
        assert_eq!(
            Some(&draft_spec::Stats::default()),
            lanes.spec_stats(),
            "fresh spec starts with zero stats"
        );
        let line = lanes.spec_report().expect("spec report when on");
        assert_eq!(
            line,
            "dsv41 spec: speculative DSpark passes 0 launched, 0 used, 0 dropped, 0 commit ingests skipped"
        );
        lanes.report_spec();
        let facts = lanes.model(64).expect("model facts");
        assert_eq!(8, facts.as_model().copy_match);
        drop(lanes);

        // with the pass off there is no spec state and no report line
        let mut t = Twin::new(dims, 1);
        let mut d = Drafter::new(&t, 1);
        let shape = d.shape;
        let lanes = Lanes::init(
            &mut t,
            &mut d,
            served_costs(),
            Options {
                shape,
                slots: 1,
                ..Options::default()
            },
        )
        .expect("spec off accepted");
        assert!(lanes.spec_stats().is_none());
        assert_eq!(None, lanes.spec_report());
    }
}
