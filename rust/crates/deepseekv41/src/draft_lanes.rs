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
//! The speculative pass (`Options::spec`) is parsed and carried for API parity
//! but not launched in this slice (the Twin drive test runs with it off); the
//! previewed `Stream` has no image list, so the upstream `images` hook is not
//! ported here either.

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
use crate::draft_spec;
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
            ..Model::default()
        };
        Ok(ModelFacts {
            base,
            window_costs: window,
            shared_costs,
        })
    }

    /// The speculative pass's counts on stderr when it is on (the gates' and
    /// the server's line). No speculative pass is launched in this slice.
    pub fn report_spec(&self) {}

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
        for key in sh.by_slot.iter().flatten() {
            if let Some(st) = sh.streams.get(key) {
                n += usize::from(st.len > 0);
            }
        }
        n >= at
    }

    fn prefill_inner(&mut self, s: *mut Stream<'_>, st: &mut St) -> Result<(), Error> {
        let slot = st.slot;
        self.settle()?;
        self.pass.reset(slot);
        self.shared.borrow_mut().depth.reset(slot);
        let (ids, max_new, sampling, logprobs, grammar_constraint) = {
            // Safety: the stream pointer is live under the lanes crate invariants.
            let stream = unsafe { &mut *s };
            (
                stream.prompt().to_vec(),
                u64::from(stream.max_new),
                sampling_of(stream.sampling),
                stream.logprobs,
                stream.grammar,
            )
        };
        self.target.admit(slot, max_new);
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
            let mut choices: Vec<Vec<u32>> =
                out.iter().map(|o| vec![0u32; o.sampled.len()]).collect();
            {
                let mut segs: Vec<Segment<'_>> = Vec::with_capacity(windows.len());
                for (i, (w, o)) in windows.iter().zip(out.iter_mut()).enumerate() {
                    // Safety: the window's stream is live under the lanes crate invariants.
                    let (sampling, logprobs) =
                        unsafe { (sampling_of((*w.stream).sampling), (*w.stream).logprobs) };
                    segs.push(Segment {
                        slot: owned[i].slot,
                        start: owned[i].len,
                        tokens: &tokens_store[i],
                        parents: w.parents,
                        draws: w.positions,
                        sampling,
                        masks: w.masks,
                        logprobs,
                        logrows: &mut o.rows[..],
                    });
                }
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
            return Ok(());
        }
        let keys: Vec<usize> = requests.iter().map(|r| r.stream as usize).collect();
        let mut owned = self.take_states(&keys)?;
        let res = self.draft_owned(requests, &mut owned);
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
        let removed = {
            let mut sh = self.shared.borrow_mut();
            match sh.streams.remove(&key) {
                Some(st) => {
                    sh.by_slot[st.slot as usize] = None;
                    Some(st)
                }
                None => None,
            }
        };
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
        if list.len() > MAX_SLOTS {
            return Err(named_error("TooManySlots"));
        }
        self.settle()?;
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
        if streams.len() > MAX_SLOTS {
            return Err(named_error("TooManySlots"));
        }
        self.settle()?;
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
    ) -> Result<(), Error> {
        let wide = self.wide_round();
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
                let deferred = self.target.keeps_history();
                if asks_now || !deferred {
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
        if self.target.has_warm() && !warm_reqs.is_empty() {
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
        let has_markov = self.opts.siblings > 0 && self.pass.markov().is_some();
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
                cand: if has_markov { Some(cd) } else { None },
                base: if has_markov { Some(bs) } else { None },
            });
        }
        self.pass.propose(&asks, &mut props)?;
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
        for i in 0..n {
            let d = depths[i];
            let count = (d as usize).min(b);
            let st = &mut owned[whose[i]];
            st.n = count as u32;
            st.held[..count].copy_from_slice(&props[i].drafts[..count]);
            for (j, &f) in props[i].conf[..count].iter().enumerate() {
                st.conf[j] = f64::from(f);
            }
            if has_markov {
                if let Some(m) = self.pass.markov() {
                    let p = &props[i];
                    let cand = p.cand.as_deref().ok_or_else(|| named_error("Candidates"))?;
                    let base = p.base.as_deref().ok_or_else(|| named_error("Candidates"))?;
                    siblings(
                        &self.opts,
                        st,
                        &m,
                        cand,
                        base,
                        asks[i].anchor,
                        asks[i].start,
                        asks[i].params,
                    )?;
                }
            }
        }
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_twin::{Dims, Drafter, Twin};
    use tensorfold_lanes::sampling::Sampling as LanesSampling;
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
    }

    #[derive(Clone, Copy)]
    struct Setup {
        siblings: u32,
        joint: u8,
        slots: u32,
        dims: Dims,
    }

    impl Default for Setup {
        fn default() -> Setup {
            Setup {
                siblings: 0,
                joint: 1,
                slots: 4,
                dims: Dims::default(),
            }
        }
    }

    struct Run {
        out: Vec<Vec<u32>>,
        drafted: u64,
        accepted: u64,
        trees: u64,
        sib_wins: u64,
        joint: u64,
        kept: [u64; 16],
    }

    fn run(cases: &[Case], setup: Setup) -> Result<Run, Error> {
        let mut t = Twin::new(setup.dims, (setup.slots + 1) as usize);
        let mut d = Drafter::new(&t, (setup.slots + 1) as usize);
        let shape = d.shape;
        let opts = Options {
            shape,
            siblings: setup.siblings,
            slots: setup.slots,
            depth: draft_depth::Settings {
                joint: setup.joint,
                ..draft_depth::Settings::default()
            },
            ..Options::default()
        };
        let costs = served_costs();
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
                .map(|cs| {
                    let mut spec = Spec::new("s", cs.prompt, cs.max_new);
                    spec.sampling = engine_sampling(cs.sampling);
                    spec.drafts = cs.drafts;
                    Box::new(Stream::init(spec))
                })
                .collect();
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
        Ok(Run {
            out,
            drafted,
            accepted,
            trees: lanes.trees(),
            sib_wins: lanes.sib_wins(),
            joint: stats.joint[0],
            kept: stats.kept,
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
            }];
            let r = run(&cases, Setup::default()).expect("drafted run");
            assert_eq!(serial(cases[0], Dims::default()), r.out[0]);
            assert!(r.accepted > 0 && r.kept[1] > 0);
            let plain_case = [Case {
                drafts: false,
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
            },
            Case {
                prompt: &P2,
                max_new: 45,
                sampling: Some(hot()),
                drafts: true,
            },
            Case {
                prompt: &P3,
                max_new: 60,
                sampling: None,
                drafts: true,
            },
            Case {
                prompt: &P2,
                max_new: 30,
                sampling: None,
                drafts: false,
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
}
