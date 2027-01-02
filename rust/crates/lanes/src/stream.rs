//! One stream (Python LaneStream) and the round loop's state for it (Python's
//! dicts keyed by stream id).
//!
//! Port of `zig/src/core/lanes/stream.zig`.

use crate::depth::State;
use crate::grammar;
use crate::plan_lanes::{self, Measured};
use crate::proposer::Proposer;
use crate::sampling::Penalties;
use crate::shape::{self, Odds, Shape};
use crate::Error;
use tensorfold_engine::{LogprobRow, Sampling};

/// Upstream: `stream.zig:11  pub const Reason`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reason {
    #[default]
    None,
    Stop,
    Length,
    Error,
    Cancelled,
}

impl Reason {
    /// Upstream: `name` — "" for none, else the tag.
    pub fn name(self) -> &'static str {
        match self {
            Reason::None => "",
            Reason::Stop => "stop",
            Reason::Length => "length",
            Reason::Error => "error",
            Reason::Cancelled => "cancelled",
        }
    }
}

/// Upstream: `stream.zig:23  pub const Mode = enum { pipe, drain, verify, exit }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Pipe,
    Drain,
    Verify,
    Exit,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Pipe => "pipe",
            Mode::Drain => "drain",
            Mode::Verify => "verify",
            Mode::Exit => "exit",
        }
    }
}

/// Upstream: `stream.zig:25-27`.
pub const LOOP_MAX_PERIOD: usize = 8;
pub const LOOP_MIN_RUN: usize = 256;
pub const LOOP_WARM_IN: usize = 64;

/// Return the shortest exact cycle at the end of a combined token prefix.
/// Upstream: `stream.zig:30  fn cycleAt`.
fn cycle_at(head: &[u32], tail: &[u32], n: usize) -> Option<u32> {
    if n < LOOP_MIN_RUN + 1 {
        return None;
    }
    for period in 1..=LOOP_MAX_PERIOD {
        if n < LOOP_MIN_RUN + period {
            break;
        }
        if n - LOOP_MIN_RUN - period < LOOP_WARM_IN {
            break;
        }
        let mut matches = true;
        for k in 1..=LOOP_MIN_RUN {
            let right = n - k;
            let left = right - period;
            let right_token = if right < head.len() { head[right] } else { tail[right - head.len()] };
            let left_token = if left < head.len() { head[left] } else { tail[left - head.len()] };
            if right_token != left_token {
                matches = false;
                break;
            }
        }
        if matches {
            return Some(period as u32);
        }
    }
    None
}

/// Return the first token index in a candidate batch that would fire the guard.
/// Upstream: `stream.zig:52  pub fn loopCut`.
pub fn loop_cut(s: &Stream, tokens: &[u32]) -> Option<usize> {
    if !s.loop_guard || !s.think_open || s.think_end < 0 || s.loop_period.is_some() {
        return None;
    }
    for (i, &token) in tokens.iter().enumerate() {
        if token as i64 == s.think_end {
            return None;
        }
        let n = s.emitted().len() + i + 1;
        if cycle_at(s.emitted(), tokens, n).is_some()
            || s.long_loop.cycle_at(s.emitted(), tokens, n).is_some()
        {
            return Some(i);
        }
    }
    None
}

/// Return the detected period at the end of committed tokens, or None.
/// Upstream: `stream.zig:62  pub fn detectLoop`.
pub fn detect_loop(emitted: &[u32]) -> Option<u32> {
    cycle_at(emitted, &[], emitted.len())
}

/// A stop-string check over the emitted tokens (the server's StopPolicy decodes
/// their tail). Upstream: `stream.zig:67  StopCheck`.
pub trait StopCheck {
    fn should_stop(&mut self, emitted: &[u32]) -> bool;
}

/// The host's answer to whether the stream's request was cancelled, asked between
/// prompt chunks. Upstream: `stream.zig:73  CancelCheck`.
pub trait CancelCheck {
    fn is_cancelled(&mut self) -> bool;
}

/// Called between prompt chunks, the pass standing at `at` (the GPU done with the
/// chunk that ends there). Upstream: `stream.zig:87  MarkHook` — the port keeps the
/// same ctx+fn pair as closures, because the hook re-enters the host with the
/// stream. `at` is a completed mark; `interrupted` is the cancellation path
/// (`stream.zig:397 keepInterruptedPrefill`) and falls back to `at` when unset.
pub struct MarkHook<'a> {
    pub at: MarkFn<'a>,
    pub interrupted: Option<MarkFn<'a>>,
}

/// One mark-hook closure: the stream pointer re-enters the host with the mark.
pub type MarkFn<'a> = Box<dyn FnMut(*mut Stream, u32) + 'a>;

impl<'a> MarkHook<'a> {
    /// A mark hook with the upstream default `interrupted: null` (fall back to `at`).
    pub fn new(at: impl FnMut(*mut Stream, u32) + 'a) -> Self {
        MarkHook {
            at: Box::new(at),
            interrupted: None,
        }
    }

    /// Upstream: `hook.at(hook.ptr, s, at)`.
    pub fn at(&mut self, s: *mut Stream, at: u32) {
        (self.at)(s, at);
    }

    /// Upstream: `(hook.interrupted orelse hook.at)(hook.ptr, s, at)`.
    pub fn interrupted(&mut self, s: *mut Stream, at: u32) {
        match self.interrupted.as_mut() {
            Some(f) => f(s, at),
            None => (self.at)(s, at),
        }
    }
}

/// A kept prompt state the backend restores before its prompt pass
/// (core/prompt_cache.zig — Phase 2), and where it keeps new ones. Upstream:
/// `stream.zig:79  Reuse`.
#[derive(Default)]
pub struct Reuse<'a> {
    /// The backend's copy of the state after `at` prompt tokens (null: start at 0).
    pub saved: *mut core::ffi::c_void,
    pub at: u32,
    /// Ascending: the pass cuts a chunk at each and calls `hook` there.
    pub marks: &'a [u32],
    pub hook: Option<MarkHook<'a>>,
    /// prompt-cache request generation shared by prompt and reply-end keeps
    pub generation: u64,
}

/// Drafts the backend holds for the stream's next round; a tree keeps its tokens
/// and parents on the host. Upstream: `stream.zig:93  Held`.
#[derive(Clone, Default)]
pub struct Held {
    pub count: u32,
    pub tokens: Option<Vec<u32>>,
    pub parents: Option<Vec<i32>>,
}

/// One image of a prompt: `tokens` placeholder rows from `at`, its grid, and
/// the visible size before padding; `hash` keys the cache.
///
/// Upstream: `stream.zig:104  pub const Image`. The engine crate keeps the
/// matching request record below lanes in the dependency graph; the lane core
/// re-exports it so a request's images forward into `Spec.images` without a
/// copy or lifetime bridge.
pub use tensorfold_engine::Image;

/// Upstream: `stream.zig:99  pub const Spec` — what a stream is asked to be.
#[derive(Default)]
pub struct Spec<'a> {
    pub id: &'a str,
    pub prompt: &'a [u32],
    pub max_new: u32,
    pub eos: &'a [u32],
    pub sampling: Option<Sampling>,
    pub drafts: bool,
    pub proposer: Option<Box<dyn Proposer + 'a>>,
    pub stop_check: Option<Box<dyn StopCheck + 'a>>,
    pub cancel_check: Option<Box<dyn CancelCheck + 'a>>,
    /// A background prompt pass asks between chunks whether real work waits
    /// (upstream `yield_check`).
    pub yield_check: Option<Box<dyn CancelCheck + 'a>>,
    pub think_budget: u32,
    pub think_close: &'a [u32],
    pub think_end: i64,
    /// Reply tokens after `think_end` at most, within `max_new` (0: `max_new`
    /// alone).
    pub answer_max: u32,
    /// Folded Memory Weights v3 state injected as virtual prefix.
    pub memory_active: bool,
    /// No learned neuron acts on its rows: the model as shipped (Request.untaught).
    /// Upstream: `stream.zig:146  untaught`.
    pub untaught: bool,
    /// None: open when a budget is set (the server's rule).
    pub think_open: Option<bool>,
    pub loop_guard: bool,
    /// With loop_guard: finish where it fires instead of forcing the close
    /// (stream.zig:139 loop_stop).
    pub loop_stop: bool,
    /// Where prefill chunks start after 0 (Python's PrefillPlan); empty: the
    /// backend's step.
    pub chunks: &'a [u32],
    /// Where each templated message begins (api.Request.message_starts); not a cut.
    pub message_starts: &'a [u32],
    /// Prompt prefix lengths a backend may keep for a later turn: the rendered history.
    pub history_len: u32,
    /// Shared system blocks kept after the history.
    pub shared_prefixes: &'a [u32],
    /// Prompt rows an earlier reply decoded (Request.decode_spans).
    pub decode_spans: &'a [[u32; 2]],
    /// Prompt images, in prompt order; a backend's tower fills their rows
    /// (`stream.zig:151 images`).
    pub images: &'a [Image<'a>],
    /// The effective prompt cache key when it differs from the prompt.
    pub key: &'a [u32],
    pub cache_salt: Option<u64>,
    pub reuse: Reuse<'a>,
    /// The target's log probabilities for each committed token, with this many best
    /// tokens.
    pub logprobs: Option<u8>,
    /// The reply's grammar, followed at each committed token (None: free).
    /// The creator frees it.
    pub grammar: Option<*mut grammar::Constraint>,
    /// A host-owned reply grammar: the stream drops it with the stream
    /// (`lane_job.zig`'s `s.grammar.deinit` at finish). Sets `grammar` when
    /// that is none.
    pub grammar_owned: Option<Box<grammar::Constraint>>,
    /// OpenAI's presence and frequency penalties (upstream `stream.zig:137`).
    pub penalties: Penalties,
    /// Recall's reader of the record while the request drafts from it (None:
    /// no record, or a stream that drafts nothing). Its owner is the job's
    /// recall slot, alive until the stream's teardown.
    pub recall: Option<*mut crate::recall::Reader>,
}

impl Spec<'_> {
    /// The defaults upstream's field table implies (drafts on, thinking closed).
    pub fn new<'a>(id: &'a str, prompt: &'a [u32], max_new: u32) -> Spec<'a> {
        Spec {
            id,
            prompt,
            max_new,
            eos: &[],
            sampling: None,
            drafts: true,
            proposer: None,
            stop_check: None,
            cancel_check: None,
            yield_check: None,
            think_budget: 0,
            think_close: &[],
            think_end: -1,
            answer_max: 0,
            memory_active: false,
            untaught: false,
            think_open: None,
            loop_guard: false,
            loop_stop: false,
            chunks: &[],
            message_starts: &[],
            history_len: 0,
            shared_prefixes: &[],
            decode_spans: &[],
            images: &[],
            key: &[],
            cache_salt: None,
            reuse: Reuse::default(),
            logprobs: None,
            grammar: None,
            grammar_owned: None,
            recall: None,
            penalties: Penalties::default(),
        }
    }
}

/// Upstream: `stream.zig:119  pub const Stream`.
pub struct Stream<'a> {
    pub id: &'a str,
    pub prompt_len: usize,
    pub max_new: u32,
    pub eos: &'a [u32],
    pub sampling: Option<Sampling>,
    pub drafts: bool,
    pub proposer: Option<Box<dyn Proposer + 'a>>,
    pub stop_check: Option<Box<dyn StopCheck + 'a>>,
    pub cancel_check: Option<Box<dyn CancelCheck + 'a>>,
    /// A background prompt pass asks between chunks whether real work waits
    /// (upstream `yield_check`).
    pub yield_check: Option<Box<dyn CancelCheck + 'a>>,
    pub think_budget: u32,
    pub think_close: &'a [u32],
    pub think_end: i64,
    pub think_open: bool,
    pub answer_max: u32,
    /// The emitted index after the first `think_end`: the answer starts there.
    pub answer_from: Option<usize>,
    /// The think block's length is in srpt's estimate of how long reasoning runs
    /// (lane_host_srpt.zig:53).
    pub think_seen: bool,
    pub loop_guard: bool,
    /// With loop_guard: finish where it fires instead of forcing the close
    /// (stream.zig:181 loop_stop).
    pub loop_stop: bool,
    pub loop_period: Option<u32>,
    /// The reasoning's runs, for passages repeated verbatim
    /// (stream.zig:183).
    long_loop: crate::long_loop::Index,
    pub chunks: &'a [u32],
    pub message_starts: &'a [u32],
    pub history_len: u32,
    pub shared_prefixes: &'a [u32],
    pub logprobs: Option<u8>,
    /// With `logprobs`: one row a token of emitted(), in order.
    pub rows: Vec<LogprobRow>,
    pub reuse: Reuse<'a>,
    pub decode_spans: &'a [[u32; 2]],
    /// Prompt images, in prompt order (`stream.zig:151 images`).
    pub images: &'a [Image<'a>],
    pub key: &'a [u32],
    pub cache_salt: Option<u64>,
    /// Prompt tokens the backend restored from `reuse` (its prompt pass started
    /// there).
    pub cached: u32,
    /// A restored stream's pass re-ran the kept rows from here (upstream
    /// `stream.zig:206  rebuilt`): a fresh_only drafter's taps.
    pub rebuilt: Option<u32>,
    /// The backend's account of why it resumed no deeper (stream.zig:207
    /// cache_why).
    pub cache_why: Option<tensorfold_core::why::Why>,
    /// The backend's restore of `reuse` failed: it prefilled from 0.
    pub reuse_failed: bool,
    /// Why the restore was refused, logged once when the borrow is reported
    /// (`stream.zig:211  reuse_error`).
    pub reuse_error: Option<crate::prompt_cache::StoreError>,
    pub context: Vec<u32>,
    pub pending: Option<u32>,
    pub force: Vec<u32>,
    pub cache_len: u64,
    pub finished: bool,
    pub reason: Reason,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Suffix-match branch rows verified (fill.zig).
    pub branch_rows: u64,
    /// Of those, rows on the accepted path.
    pub branch_accepted: u64,
    /// Recent share of grafted rows kept; a read of the chain that grafted none
    /// counts as a miss.
    pub graft_hit: f64,
    /// The same for rows Recall's candidates grafted, kept apart. Upstream:
    /// `stream.zig:237  recall_hit`.
    pub recall_hit: f64,
    /// Recall's reader of the record (the job's slot, not owned here).
    pub recall: Option<*mut crate::recall::Reader>,
    /// How often the target took the head's rank-r lane at each depth (head trees).
    pub odds: Option<Odds>,
    /// The shape of the held tree drafts.
    pub lanes: Option<Box<Shape>>,
    /// Tree lanes verified and taken.
    pub landed: [[[u32; 2]; shape::RANKS]; shape::MAX_DEPTH],
    /// The planner's picks: each tree size, then chain + grafts.
    pub picks: [u32; plan_lanes::SIZES.len() + 1],
    /// Grafted rows the planner left this round's window (None: no planner).
    pub graft_room: Option<u32>,
    /// Head levels drafted for the held window.
    pub held_levels: u32,
    /// The stream's round time beyond its window and head levels (ms, recent):
    /// chains, and trees.
    pub round_over: Option<f64>,
    pub tree_over: Option<f64>,
    /// Each pick's round times past its table price.
    pub measured: [Measured; plan_lanes::SIZES.len() + 1],
    /// The pick that shaped the held window, at its table price.
    pub priced: Option<(usize, f64)>,
    pub min_rows: u32,
    pub paused: bool,
    /// One neural round follows a rejected root copy (stream.zig:219
    /// root_copy_miss).
    pub root_copy_miss: bool,
    /// Folded Memory Weights v3 state injected as virtual prefix.
    pub memory_active: bool,
    /// No learned neuron acts on its rows: the model as shipped (Request.untaught).
    /// Upstream: `stream.zig:199  untaught`.
    pub untaught: bool,
    /// The reply's grammar, followed at each committed token.
    pub grammar: Option<*mut grammar::Constraint>,
    /// The stream's own reply grammar, dropped with it (upstream finish
    /// frees the job's `s.grammar` after the finished event).
    grammar_owned: Option<Box<grammar::Constraint>>,
    /// Host grammar work over the reply (`grammar_time.zig`).
    pub grammar_time: tensorfold_engine::grammar_time::Sum,
    /// Host grammar work in the current step (`grammar_time.zig` Round).
    pub grammar_round: tensorfold_engine::grammar_time::Round,
    /// OpenAI's presence and frequency penalties, applied where the backend asks.
    pub penalties: Penalties,
    /// Why the reply ended, when it was not a stop or a length.
    pub problem: &'static str,
    /// The last routed proposal request's depth (None: legacy; zero until
    /// it succeeds) (stream.zig:258).
    pub proposal_depth: Option<u32>,
    /// Prompt rows the backend has filled, for progress reports
    /// (stream.zig's `fill_at`).
    pub fill_at: std::sync::atomic::AtomicU32,
    /// The lane host bills this prompt step's time to decoders: end it on the
    /// device (stream.zig:225  settle_step).
    pub settle_step: bool,
    pub depth: Option<State>,
    pub mode: Option<Mode>,
    pub next: Option<Held>,
    pub inflight: Option<u64>,
    pub served: Option<u64>,
    pub granted: Option<u32>,
    /// What the last grant measured it can gain.
    pub grant_gain: Option<f64>,
    /// The grant stopped short of the held drafts: the width did not bind.
    pub grant_short: bool,
    /// Last full head prices, retained through zero-row rounds
    /// (stream.zig:262 draft_chances).
    pub draft_chances: Vec<f64>,
    /// First chance a cut left unknown (stream.zig:263 draft_chances_cut).
    pub draft_chances_cut: Option<usize>,
    pub copy_width: Option<u32>,
    /// Completed rounds before the next calibration trial is owed
    /// (stream.zig:220 cost_probe_after).
    pub cost_probe_after: u64,
    /// The latest trial interval, including its expected repayment bound
    /// (stream.zig:221 cost_probe_spacing).
    pub cost_probe_spacing: u64,
    /// Per-width losing-trial retry deadlines (stream.zig:222 cost_probes).
    pub cost_probes: [crate::lone_costs::Cooldown; 129],
    /// Priced selection, consumed only by its completed width
    /// (stream.zig:223 cost_probe_trial).
    pub cost_probe_trial: Option<crate::lone_costs::Trial>,
    /// A round beside another stream: its times are not this stream's alone
    /// (stream.zig:224 shared_round).
    pub shared_round: bool,
    /// Its own prices started from the engine's kept calibration
    /// (stream.zig:225 prices_seeded).
    pub prices_seeded: bool,
    /// A lone context copy's rows that landed, decayed, by short and long
    /// match (-1: unprimed) (stream.zig:228 copy_landed).
    pub copy_landed: [f64; 2],
    /// And its chains that broke before their end (stream.zig:229 copy_broke).
    pub copy_broke: [f64; 2],
    /// A copy window's rows that landed, decayed, by source: context, Recall
    /// (-1: unprimed) (stream.zig:230 copied_landed).
    pub copied_landed: [f64; 2],
    /// And its copies that broke before their end (stream.zig:231 copied_broke).
    pub copied_broke: [f64; 2],
}

// Safety: a stream crosses threads exactly once, queued inside its job (the
// host's `submit` to the engine thread); from there the single engine thread
// drives it alone (the crate's invariants, lib.rs). The raw pointers it carries
// (the reuse state) are the host's own and unused until Phase 2's cache.
unsafe impl Send for Stream<'_> {}

impl<'a> Stream<'a> {
    /// Upstream: `init` (stream.zig:173).
    pub fn init(spec: Spec<'a>) -> Stream<'a> {
        let think_open = spec
            .think_open
            .unwrap_or(spec.think_budget > 0 || (spec.loop_guard && spec.think_end >= 0));
        // a kept prefix is filled from the start (stream.zig:293)
        let initial_fill = if spec.reuse.saved.is_null() { 0 } else { spec.reuse.at };
        let mut context = Vec::with_capacity(spec.prompt.len());
        context.extend_from_slice(spec.prompt);
        let mut owned_grammar = spec.grammar_owned;
        let grammar = spec.grammar.or_else(|| {
            owned_grammar
                .as_deref_mut()
                .map(|g| g as *mut grammar::Constraint)
        });
        let mut s = Stream {
            id: spec.id,
            prompt_len: spec.prompt.len(),
            max_new: spec.max_new,
            eos: spec.eos,
            sampling: spec.sampling,
            drafts: spec.drafts,
            proposer: if spec.drafts { spec.proposer } else { None },
            stop_check: spec.stop_check,
            cancel_check: spec.cancel_check,
            yield_check: spec.yield_check,
            think_budget: spec.think_budget,
            think_close: spec.think_close,
            think_end: spec.think_end,
            answer_max: spec.answer_max,
            answer_from: None,
            think_seen: false,
            think_open,
            loop_guard: spec.loop_guard,
            loop_stop: spec.loop_stop,
            loop_period: None,
            long_loop: crate::long_loop::Index::default(),
            chunks: spec.chunks,
            message_starts: spec.message_starts,
            history_len: spec.history_len,
            shared_prefixes: spec.shared_prefixes,
            logprobs: spec.logprobs,
            rows: Vec::new(),
            reuse: spec.reuse,
            decode_spans: spec.decode_spans,
            images: spec.images,
            key: spec.key,
            cache_salt: spec.cache_salt,
            cached: 0,
            rebuilt: None,
            cache_why: None,
            reuse_failed: false,
            reuse_error: None,
            context,
            pending: None,
            force: Vec::new(),
            cache_len: 0,
            finished: false,
            reason: Reason::None,
            rounds: 0,
            drafted: 0,
            accepted: 0,
            branch_rows: 0,
            branch_accepted: 0,
            graft_hit: 1.0,
            recall_hit: 1.0,
            recall: spec.recall,
            odds: None,
            lanes: None,
            landed: [[[0, 0]; shape::RANKS]; shape::MAX_DEPTH],
            picks: [0; plan_lanes::SIZES.len() + 1],
            graft_room: None,
            held_levels: 0,
            round_over: None,
            tree_over: None,
            measured: [Measured::default(); plan_lanes::SIZES.len() + 1],
            priced: None,
            min_rows: 0,
            paused: false,
            root_copy_miss: false,
            depth: None,
            mode: None,
            next: None,
            inflight: None,
            served: None,
            granted: None,
            grant_gain: None,
            memory_active: spec.memory_active,
            untaught: spec.untaught,
            grant_short: false,
            draft_chances: Vec::new(),
            draft_chances_cut: None,
            copy_width: None,
            cost_probe_after: 8,
            cost_probe_spacing: 8,
            cost_probes: [crate::lone_costs::Cooldown::default(); 129],
            cost_probe_trial: None,
            shared_round: false,
            prices_seeded: false,
            copy_landed: [-1.0, -1.0],
            copy_broke: [0.0, 0.0],
            copied_landed: [-1.0, -1.0],
            copied_broke: [0.0, 0.0],
            grammar,
            grammar_owned: owned_grammar,
            grammar_time: tensorfold_engine::grammar_time::Sum::default(),
            grammar_round: tensorfold_engine::grammar_time::Round::default(),
            penalties: spec.penalties,
            problem: "",
            proposal_depth: None,
            fill_at: std::sync::atomic::AtomicU32::new(initial_fill),
            settle_step: false,
        };
        // under a grammar a forced close ends at the think end: the grammar
        // takes the reply from the next token (stream.zig:306)
        if let Some(g) = s.grammar {
            // SAFETY: the constraint is the creator's, live for the stream.
            let g = unsafe { &mut *g };
            if let Some(end) = g.after()
                && let Some(at) = s.think_close.iter().position(|t| *t == end)
            {
                s.think_close = &s.think_close[..=at];
            }
            // grammar_budget counts the reply's tokens against the limits
            // budgetLeft reads (stream.zig:310).
            if let Some(b) = g.budget_mut() {
                b.max_new = spec.max_new;
                b.answer_max = spec.answer_max;
                b.think_end = spec.think_end;
            }
        }
        s
    }

    /// A reply grammar the stream owns: it follows committed tokens and drops
    /// with the stream (upstream finish's `s.grammar.deinit`). The think-end
    /// trim and budget limits `Stream.init` applies to a creator grammar apply
    /// here too.
    pub fn set_grammar(&mut self, constraint: Box<grammar::Constraint>) {
        let mut owned = Some(constraint);
        let ptr = owned
            .as_deref_mut()
            .map(|g| g as *mut grammar::Constraint);
        self.grammar_owned = owned;
        self.grammar = ptr;
        if let Some(g) = ptr {
            // SAFETY: the boxed constraint lives in `self.grammar_owned` for
            // the stream's life.
            let g = unsafe { &mut *g };
            if let Some(end) = g.after()
                && let Some(at) = self.think_close.iter().position(|t| *t == end)
            {
                self.think_close = &self.think_close[..=at];
            }
            if let Some(b) = g.budget_mut() {
                b.max_new = self.max_new;
                b.answer_max = self.answer_max;
                b.think_end = self.think_end;
            }
        }
    }

    /// Forget the round loop's state (Python `_release_stream_state`).
    /// Upstream: `dropRoundState` (stream.zig:205).
    pub fn drop_round_state(&mut self) {
        self.drop_held();
        self.depth = None;
        self.mode = None;
        self.inflight = None;
        self.served = None;
        self.granted = None;
        self.grant_short = false;
        self.grant_gain = None;
        self.draft_chances.clear();
        self.draft_chances_cut = None;
        self.copy_width = None;
        self.proposal_depth = None;
    }

    /// Upstream: `dropHeld`.
    pub fn drop_held(&mut self) {
        self.next = None;
        self.lanes = None;
    }

    pub fn prompt(&self) -> &[u32] {
        &self.context[..self.prompt_len]
    }

    /// A long cycle ending at the last committed token (the runs before it
    /// indexed), then that token's run indexed (stream.zig:377 longCycle).
    fn long_cycle(&mut self) -> Option<u32> {
        let Stream {
            context,
            prompt_len,
            long_loop,
            ..
        } = self;
        let e = &context[*prompt_len..];
        let period = long_loop.cycle_at(e, &[], e.len());
        long_loop.add_assume_capacity(e);
        period
    }

    pub fn emitted(&self) -> &[u32] {
        &self.context[self.prompt_len..]
    }

    pub fn budget_left(&self) -> i64 {
        let left = self.max_new as i64 - self.emitted().len() as i64;
        let Some(at) = self.answer_from else {
            return left;
        };
        if self.answer_max == 0 {
            return left;
        }
        left.min(self.answer_max as i64 - (self.emitted().len() - at) as i64)
    }

    /// Whether the request was cancelled (false with no hook); a prompt pass asks
    /// before each chunk. Upstream: `isCancelled`.
    pub fn is_cancelled(&mut self) -> bool {
        match &mut self.cancel_check {
            Some(c) => c.is_cancelled(),
            None => false,
        }
    }

    /// Keep a completed, resumable prompt prefix before cancellation releases the
    /// backend's state. Upstream: `stream.zig:397  keepInterruptedPrefill`.
    pub fn keep_interrupted_prefill(&mut self, at: u32) {
        if at <= self.cached || at as usize >= self.prompt_len {
            return;
        }
        let sp: *mut Stream<'a> = self;
        if let Some(hook) = self.reuse.hook.as_mut() {
            hook.interrupted(sp, at);
        }
    }

    /// Whether a background prompt pass should step aside now (false with no
    /// hook); asked before each chunk. Upstream: `Stream.yields`
    /// (stream.zig:403).
    pub fn yields(&mut self) -> bool {
        match &mut self.yield_check {
            Some(c) => c.is_cancelled(),
            None => false,
        }
    }

    fn budget_active(&self) -> bool {
        self.think_open && self.think_budget > 0 && !self.think_close.is_empty()
    }

    /// The index the thinking budget replaces with `think_close[0]`, or None if the
    /// block closed first. Upstream: `thinkCut`.
    pub fn think_cut(&self, tokens: &[u32]) -> Option<usize> {
        if !self.budget_active() {
            return None;
        }
        let done = self.emitted().len();
        for (i, &t) in tokens.iter().enumerate() {
            if done + i + 1 >= self.think_budget as usize {
                return Some(i);
            }
            if t as i64 == self.think_end {
                return None;
            }
        }
        None
    }

    /// Python `think_cut([-1]) == 0`: the next position is the budget's cut.
    /// Upstream: `cutsNext`.
    pub fn cuts_next(&self) -> bool {
        self.budget_active() && self.emitted().len() + 1 >= self.think_budget as usize
    }

    /// Whether the thinking budget's close is due within `rows` committed
    /// tokens. Upstream: `stream.zig:424  budgetWithin`.
    pub fn budget_within(&self, rows: usize) -> bool {
        self.budget_active() && self.emitted().len() + rows >= self.think_budget as usize
    }

    /// Begin the thinking budget's close: its first token now, the rest forced
    /// after it. Upstream: `startClose`.
    pub fn start_close(&mut self) -> u32 {
        self.think_open = false;
        self.force.clear();
        self.force.extend_from_slice(&self.think_close[1..]);
        self.think_close[0]
    }

    /// Tokens a round may commit before the length limit or the thinking budget's
    /// cut. Upstream: `draftRoom`.
    pub fn draft_room(&self) -> i64 {
        let mut room = self.budget_left();
        if self.budget_active() {
            room = room.min(self.think_budget as i64 - self.emitted().len() as i64);
        }
        room
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    /// Each held tree lane whose parent row the round reached: the target took it
    /// or not (its depth and rank). Upstream: `observeLanes`.
    pub fn observe_lanes(&mut self, l: &Shape, path: &[u32]) {
        let mut on = [false; 256];
        for &r in path {
            if (r as usize) < on.len() {
                on[r as usize] = true;
            }
        }
        for (i, (&par, (&d, &r))) in l
            .parents
            .iter()
            .zip(l.depths.iter().zip(l.ranks.iter()))
            .enumerate()
        {
            let parent_row: usize = if par < 0 { 0 } else { 1 + par as usize };
            if !on[parent_row] {
                continue;
            }
            let took = on[1 + i];
            if let Some(odds) = &mut self.odds {
                odds.observe(d as usize, r as usize, took);
            }
            if (d as usize) < shape::MAX_DEPTH && (r as usize) < shape::RANKS {
                self.landed[d as usize][r as usize][0] += 1;
                self.landed[d as usize][r as usize][1] += u32::from(took);
            }
        }
    }

    /// Append tokens, and with `logprobs` their rows, until the stream finishes;
    /// how many landed. Upstream: `commit` (stream.zig:302).
    pub fn commit(&mut self, tokens: &[u32], rows: &[LogprobRow]) -> Result<usize, Error> {
        if rows.len() != if self.logprobs.is_some() { tokens.len() } else { 0 } {
            return Err(Error::LogprobRowsMismatch);
        }
        if self.loop_guard
            && self.think_open
            && self.think_end >= 0
            && self.loop_period.is_none()
        {
            let end = tokens
                .iter()
                .position(|&t| t as i64 == self.think_end)
                .unwrap_or(tokens.len());
            self.long_loop.reserve(self.emitted().len() + end);
        }
        let mut landed: usize = 0;
        for (i, &t) in tokens.iter().enumerate() {
            if self.finished {
                break;
            }
            if let Some(g) = self.grammar {
                // SAFETY: the constraint is the creator's, live for the stream.
                if !unsafe { &mut *g }.follow(t)? {
                    self.finished = true;
                    self.reason = Reason::Error;
                    self.problem = "the reply's grammar rejected a chosen token";
                    break;
                }
            }
            self.context.push(t);
            if !rows.is_empty() {
                self.rows.push(rows[i]);
            }
            landed += 1;
            if t as i64 == self.think_end {
                self.think_open = false;
                if self.answer_from.is_none() {
                    self.answer_from = Some(self.emitted().len());
                }
            }
            if let Some(g) = self.grammar {
                // SAFETY: the constraint is the creator's, live for the stream.
                if unsafe { &*g }.finished() && !self.is_eos(t) {
                    // the grammar's stop token ends the reply (eos ignored or not)
                    self.finished = true;
                    self.reason = Reason::Stop;
                    break;
                }
            }
            let fire = if self.loop_guard
                && self.think_open
                && self.think_end >= 0
                && self.loop_period.is_none()
            {
                detect_loop(self.emitted()).or_else(|| self.long_cycle())
            } else {
                None
            };
            let stopped = self.stopped();
            if self.is_eos(t) || stopped {
                self.finished = true;
                self.reason = Reason::Stop;
            } else if let Some(period) = fire {
                self.loop_period = Some(period);
                if self.budget_left() <= 0 {
                    self.finished = true;
                    self.reason = Reason::Length;
                } else if self.think_close.is_empty() || self.loop_stop {
                    self.finished = true;
                    self.reason = Reason::Stop;
                } else {
                    self.think_open = false;
                    self.force.clear();
                    self.force.extend_from_slice(self.think_close);
                }
                break;
            } else if self.budget_left() <= 0 {
                self.finished = true;
                self.reason = Reason::Length;
            }
        }
        Ok(landed)
    }

    fn stopped(&mut self) -> bool {
        // The check re-enters the host with the emitted tail. The checker lives in
        // one field and the tail in another; the raw pointer keeps the two borrows
        // apart the way upstream's ctx pointer does (the crate's invariants hold:
        // the checker does not touch the stream).
        let Some(check) = self.stop_check.as_deref_mut() else {
            return false;
        };
        let check: *mut dyn StopCheck = check;
        let tail = &self.context[self.prompt_len..];
        // Safety: the checker is the stream's own; it must not re-enter the stream.
        unsafe { (*check).should_stop(tail) }
    }

    pub fn pop_force(&mut self) -> Option<u32> {
        if self.force.is_empty() {
            return None;
        }
        Some(self.force.remove(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors stream.zig:348 "commit stops at eos and length".
    #[test]
    fn commit_stops_at_eos_and_length() {
        let mut s = Stream::init(Spec {
            id: "a",
            prompt: &[1, 2],
            max_new: 3,
            eos: &[9],
            ..Spec::new("a", &[1, 2], 3)
        });
        assert_eq!(s.commit(&[5, 9, 7], &[]).unwrap(), 2);
        assert_eq!(s.emitted(), [5, 9]);
        assert!(s.finished && s.reason == Reason::Stop);
    }

    /// Mirrors stream.zig:357: a logprob stream lands a row with each token, and
    /// refuses tokens without rows.
    #[test]
    fn logprob_streams_land_rows_and_refuse_without() {
        let mut s = Stream::init(Spec {
            id: "a",
            prompt: &[1, 2],
            max_new: 3,
            eos: &[9],
            logprobs: Some(0),
            ..Spec::new("a", &[1, 2], 3)
        });
        assert_eq!(s.commit(&[5], &[]).unwrap_err(), Error::LogprobRowsMismatch);
        let rows = [
            LogprobRow { token: 5, logprob: -0.5, ..Default::default() },
            LogprobRow { token: 9, logprob: -1.0, ..Default::default() },
            LogprobRow { token: 7, logprob: -2.0, ..Default::default() },
        ];
        assert_eq!(s.commit(&[5, 9, 7], &rows).unwrap(), 2);
        assert_eq!(s.rows.len(), 2);
        assert_eq!(s.rows[1].token, 9);
    }

    /// Mirrors stream.zig:368: the loop guard stops at the cap even when no cycle
    /// fires.
    #[test]
    fn loop_guard_stops_at_the_cap() {
        let tokens: Vec<u32> = (0..20).map(|i| 100 + i as u32).collect();
        let mut guarded = Stream::init(Spec {
            id: "guarded",
            prompt: &[1],
            max_new: 10,
            think_close: &[90, 91, 92],
            think_end: 91,
            loop_guard: true,
            ..Spec::new("guarded", &[1], 10)
        });
        assert_eq!(guarded.commit(&tokens, &[]).unwrap(), 10);
        assert!(guarded.finished && guarded.reason == Reason::Length);
    }

    /// Mirrors stream.zig:378: the loop guard fires, closes thinking, and latches
    /// once.
    #[test]
    fn loop_guard_fires_closes_and_latches() {
        let mut tokens: Vec<u32> = Vec::new();
        for i in 0..LOOP_WARM_IN {
            tokens.push(1000 + i as u32);
        }
        tokens.extend(std::iter::repeat_n(7, 257));
        let mut s = Stream::init(Spec {
            id: "loop",
            prompt: &[1],
            max_new: 400,
            think_close: &[90, 91, 92],
            think_end: 91,
            loop_guard: true,
            ..Spec::new("loop", &[1], 400)
        });
        assert_eq!(s.commit(&tokens, &[]).unwrap(), 321);
        assert_eq!(s.loop_period, Some(1));
        assert!(!s.finished && !s.think_open && s.force.len() == 3);
        while let Some(token) = s.pop_force() {
            s.commit(&[token], &[]).unwrap();
        }
        assert!(!s.finished && s.force.is_empty());
        s.commit(&[8], &[]).unwrap();
        assert!(!s.finished && s.loop_period == Some(1));
    }

    /// The fill counter starts empty and is the backend's to advance
    /// (stream.zig's `fill_at`), and a progress event carries its counts.
    #[test]
    fn the_fill_counter_starts_empty_and_progress_carries_its_counts() {
        use std::sync::atomic::Ordering;
        let s = Stream::init(Spec::new("f", &[1], 4));
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 0);
        s.fill_at.store(3, Ordering::Relaxed);
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 3);
        let event = tensorfold_engine::Event::Progress {
            done: 3,
            total: 8,
            cached: 1,
        };
        match event {
            tensorfold_engine::Event::Progress {
                done,
                total,
                cached,
            } => assert_eq!((done, total, cached), (3, 8, 1)),
            _ => panic!("a progress event"),
        }
        assert!(!tensorfold_engine::Request::default().return_progress);
    }

    /// The proposal plumbing's defaults: a request is unrouted, a backend
    /// without a proposal head refuses, and the depth resets with the round
    /// state (backend.zig:74, stream.zig:258).
    #[test]
    fn the_proposal_plumbing_defaults_and_resets() {
        let mut s = Stream::init(Spec::new("p", &[1], 4));
        s.proposal_depth = Some(3);
        s.drop_round_state();
        assert_eq!(s.proposal_depth, None);
        let r = crate::backend::DraftRequest::new(&mut s, &[], 0, 1, 0);
        assert!(r.plan.is_none());
        let mut f = crate::fake::Fake::new();
        assert!(matches!(
            crate::backend::Backend::proposal_draft(&mut f, &[]),
            Err(Error::Backend(_))
        ));
        crate::backend::Backend::clear_proposals(&mut f, &mut s);
    }

    /// A grammar taking only token 5.
    struct OnlyFive;

    impl crate::grammar::Rules for OnlyFive {
        fn accept(&mut self, token: u32) -> Result<bool, crate::grammar::Error> {
            Ok(token == 5)
        }
        fn rollback(&mut self, _: usize) -> Result<(), crate::grammar::Error> {
            Ok(())
        }
        fn terminated(&self) -> bool {
            false
        }
        fn fill(&mut self, words: &mut [u32]) -> Result<(), crate::grammar::Error> {
            if let Some(w) = words.first_mut() {
                *w = 1 << 5;
            }
            Ok(())
        }
        fn drafts(&mut self, _: &mut [u32]) -> Result<usize, crate::grammar::Error> {
            Ok(0)
        }
    }

    /// Mirrors stream.zig:489: a rejected token never lands and ends the reply
    /// as an error.
    #[test]
    fn a_grammar_rejects_a_token_before_it_lands() {
        let mut c = crate::grammar::Constraint::init(Box::new(OnlyFive), 1, None);
        let mut s = Stream::init(Spec {
            grammar: Some(&mut c),
            ..Spec::new("g", &[1], 8)
        });
        assert_eq!(s.commit(&[5], &[]).unwrap(), 1);
        assert_eq!(s.commit(&[6], &[]).unwrap(), 0);
        assert!(s.finished);
        assert_eq!(s.reason, Reason::Error);
        assert_eq!(s.problem, "the reply's grammar rejected a chosen token");
        assert_eq!(s.emitted(), [5]);
    }

    /// A grammar that terminates once it takes 5.
    struct FiveDone {
        done: bool,
    }

    impl crate::grammar::Rules for FiveDone {
        fn accept(&mut self, token: u32) -> Result<bool, crate::grammar::Error> {
            self.done = token == 5;
            Ok(self.done)
        }
        fn rollback(&mut self, _: usize) -> Result<(), crate::grammar::Error> {
            Ok(())
        }
        fn terminated(&self) -> bool {
            self.done
        }
        fn fill(&mut self, _: &mut [u32]) -> Result<(), crate::grammar::Error> {
            Ok(())
        }
        fn drafts(&mut self, _: &mut [u32]) -> Result<usize, crate::grammar::Error> {
            Ok(0)
        }
    }

    /// Mirrors stream.zig:504: the grammar's stop token ends the reply.
    #[test]
    fn a_finished_grammar_ends_the_reply_at_its_stop_token() {
        let mut c = crate::grammar::Constraint::init(Box::new(FiveDone { done: false }), 1, None);
        let mut s = Stream::init(Spec {
            grammar: Some(&mut c),
            ..Spec::new("g", &[1], 8)
        });
        assert_eq!(s.commit(&[5], &[]).unwrap(), 1);
        assert!(s.finished);
        assert_eq!(s.reason, Reason::Stop);
    }

    /// Mirrors stream.zig:306: a grammar's think end trims the forced close
    /// list.
    #[test]
    fn a_grammars_think_end_trims_the_forced_close_list() {
        let mut c = crate::grammar::Constraint::init(Box::new(OnlyFive), 1, Some(91));
        let s = Stream::init(Spec {
            grammar: Some(&mut c),
            think_close: &[90, 91, 92],
            think_end: 91,
            ..Spec::new("g", &[1], 8)
        });
        assert_eq!(s.think_close, [90, 91]);
    }
}
