//! The lane round loop (Python FamilyRounds and SharedRounds): every decision and
//! cost update in Python's order.
//!
//! Port of `zig/src/core/lanes/engine.zig`. Stream pointers follow the crate's
//! invariants (lib.rs); the arena's contract is on `Engine::arena`.

use crate::backend::{Backend, Clock, DraftRequest, Feed, Verified};
use crate::config::Config;
use crate::depth::Rule;
use crate::events::{f, Log, Value};
use crate::fill;
use crate::lone_costs;
use crate::plan_lanes::{self, Costs, Grafts};
use crate::shape;
use crate::stream::{self, Held, Mode, Stream};
use crate::windows::{self, Kind, Plan};
use crate::{Error, Mark};
use bumpalo::Bump;
use tensorfold_engine::LogprobRow;

/// Upstream: `engine.zig:23-25` — the round's outcome records.
pub(crate) struct Outcome {
    #[allow(dead_code)]
    pub(crate) got: &'static [u32],
    pub(crate) path: &'static [u32],
    pub(crate) cut: Option<usize>,
    pub(crate) follow: &'static [u32],
}

#[derive(Clone, Copy)]
struct Result_ {
    rows: u32,
    keep: u32,
}

pub(crate) struct Unread {
    pub(crate) event: usize,
    pub(crate) handle: u64,
}

/// How a stream's first drafts are sized: the depth rule, or the head's whole
/// reach under node probabilities. Upstream: `open.zig:33  pub const Reach`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenReach {
    Rule,
    Head,
}

/// A host environment lookup (`TF_SHARED_PRICE_LOG`), an injectable seam so
/// tests never mutate the process environment.
pub type EnvLookup<'a> = &'a dyn Fn(&str) -> Option<String>;

/// Upstream: `engine.zig:27  pub const Engine`.
pub struct Engine<'a> {
    pub cfg: &'a Config,
    pub backend: &'a mut dyn Backend,
    pub clock: &'a mut dyn Clock,
    /// The decision log, when the recorder is on (null in production).
    pub log: Option<Log>,
    /// A family's row policy in place of the built-in allocation (`lanes/trim.zig`).
    pub trim: Option<Box<dyn crate::trim::Trim + 'a>>,
    /// The grammar worker pool state (lanes/grammar_parallel.zig State).
    pub grammar_workers: crate::grammar_parallel::State,
    /// Host grammar timings for the current step (`grammar_time.zig Round`).
    pub grammar_round: tensorfold_engine::grammar_time::Round,
    /// A lone draft deferred to the next host step (`late_draft.zig State`).
    pub late: crate::late_draft::State,
    /// `TF_SHARED_PRICE_LOG`, read at the first priced shared round
    /// (`price_log.zig`).
    pub price_log: Option<bool>,
    /// A host environment lookup seam (`price_log::enabled`); None reads the
    /// process environment. Keeps tests from mutating process state.
    pub env: Option<EnvLookup<'a>>,
    /// Preemption queue and counters (`preempt.zig State`).
    pub preempt: crate::preempt::State,
    pub rule: Rule,
    /// Admitted streams in admission order (Python `_live`).
    pub live: Vec<*mut Stream<'a>>,
    pub drafted: u64,
    pub accepted: u64,
    pub shared_rounds: u64,
    /// This step has one live stream: its copies may take their ramp.
    pub alone: bool,
    pub steps: u64,
    /// The newest lone calibrations, greedy then sampled, a band each
    /// (engine.zig:50 lone_kept).
    pub lone_kept: [[Option<lone_costs::Kept>; lone_costs::BANDS]; 2],
    /// A round's temporaries.
    arena: Bump,
    /// Queued draws the log reads at the step's end (the trail resolves them).
    pub(crate) unread: Vec<Unread>,
}

// Safety: the host moves the whole engine across exactly one thread boundary
// (its construction to the engine thread, inside the host); from there the one
// engine thread touches it alone, under the crate's invariants (lib.rs). The
// status and submit paths reach only the host's own shared state, never the
// core.
unsafe impl Send for Engine<'_> {}

impl<'a> Engine<'a> {
    /// Upstream: `init` (engine.zig:43).
    pub fn init(
        cfg: &'a Config,
        backend: &'a mut dyn Backend,
        clock: &'a mut dyn Clock,
    ) -> Engine<'a> {
        let mut rule = Rule::new(
            cfg.k.clone(),
            &cfg.depth_prior,
            cfg.most_drafts,
            &cfg.family_costs,
            &cfg.shared_costs,
            cfg.mtp_step_ms,
            cfg.plain_guard,
            cfg.node_probabilities,
            cfg.batch_rows,
        );
        rule.confidence_floor = cfg.draft_confidence;
        rule.copy_guard = cfg.copy_guard;
        rule.shared_cap = cfg.shared_mtp_cap;
        rule.granted_depth = cfg.granted_depth;
        rule.batched_heads = cfg.draft_streams;
        rule.plain_streams = cfg.plain_streams;
        rule.draft_step_ms = cfg.draft_step_ms;
        Engine {
            cfg,
            backend,
            clock,
            log: None,
            trim: None,
            grammar_workers: crate::grammar_parallel::State::default(),
            grammar_round: tensorfold_engine::grammar_time::Round::default(),
            late: crate::late_draft::State::default(),
            price_log: None,
            env: None,
            preempt: crate::preempt::State::default(),
            rule,
            live: Vec::new(),
            drafted: 0,
            accepted: 0,
            shared_rounds: 0,
            alone: true,
            steps: 0,
            lone_kept: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            arena: Bump::new(),
            unread: Vec::new(),
        }
    }

    /// The round's arena. Upstream's arena is a separate allocator whose product
    /// slices outlive any one borrow of the engine; this accessor gives the port
    /// the same shape.
    ///
    /// Safety: sound under the crate's invariants — one thread owns the engine,
    /// the arena resets only between rounds (`reset` below), and every slice the
    /// arena gives out is dead before the round that allocated it ends (the
    /// round's temporaries never escape `step`/`add_stream`).
    pub(crate) fn arena(&self) -> &'static Bump {
        unsafe { &*(&self.arena as *const Bump) }
    }

    /// Upstream: `_ = e.arena.reset(.retain_capacity)` — the round's temporaries
    /// die with the round.
    pub(crate) fn reset_arena(&mut self) {
        self.arena.reset();
    }

    /// Streams holding or about to hold a row (paused ones included).
    /// Upstream: `activeCount`.
    pub fn active_count(&self) -> usize {
        self.live
            .iter()
            .filter(|&&s| unsafe { !(*s).finished })
            .count()
    }

    /// Whether the backend fills prompts by chunks (`prefill_step`), upstream
    /// `open.zig:155  pub fn fills`.
    pub fn fills(&self) -> bool {
        self.backend.has_fill_step()
    }

    /// Streams a decode round runs: unfinished and not paused (`lane_host_fill.zig:319  pub fn runnable`).
    pub fn runnable(&self) -> usize {
        self.live
            .iter()
            .filter(|&&s| {
                // Safety: every live entry is a live boxed stream under the crate invariants.
                let s = unsafe { &*s };
                !s.finished && !s.paused
            })
            .count()
    }

    /// Prefill a stream, draw its first token and ask for its first drafts; it
    /// takes part from the next round. Upstream: `addStream` (engine.zig:80).
    ///
    /// Safety: `s` per the crate invariants; the engine adopts it.
    ///
    /// # Safety
    ///
    /// `s` is a live, boxed stream this engine owns from its admission until
    /// its release (the crate's invariants, lib.rs).
    pub unsafe fn add_stream(&mut self, s: *mut Stream<'a>) -> Result<(), Error> {
        // Safety: the stream pointer, under the crate invariants.
        unsafe { self.add_stream_noted(s, None, &mut |_, _, _| {}, None) }
    }

    /// [`Engine::add_stream`] reporting each stepped prompt chunk's
    /// (filled rows, prompt rows, cached rows) to `progress`.
    ///
    /// # Safety
    ///
    /// As [`Engine::add_stream`].
    pub unsafe fn add_stream_with(
        &mut self,
        s: *mut Stream<'a>,
        progress: &mut dyn FnMut(u32, u32, u32),
    ) -> Result<(), Error> {
        unsafe { self.add_stream_noted(s, None, progress, None) }
    }

    /// [`Engine::add_stream`] with the handoff hook called after the first
    /// token commits and before initial drafts are prepared. Upstream:
    /// `open.addCommitted` (open.zig:19).
    ///
    /// # Safety
    ///
    /// As [`Engine::add_stream`].
    pub unsafe fn add_stream_committed(
        &mut self,
        s: *mut Stream<'a>,
        hook: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        unsafe { self.add_stream_noted(s, Some(hook), &mut |_, _, _| {}, None) }
    }

    /// `add_stream_committed` with a completion flag set once the prompt pass
    /// completes, before the first token can fail. Upstream: `open.addNoted`.
    unsafe fn add_stream_noted(
        &mut self,
        s: *mut Stream<'a>,
        hook: Option<&mut dyn FnMut()>,
        progress: &mut dyn FnMut(u32, u32, u32),
        done: Option<&mut bool>,
    ) -> Result<(), Error> {
        self.reset_arena();
        // Safety: the stream pointer, under the crate invariants.
        let stream = unsafe { &mut *s };
        crate::trail::event(
            self,
            &[f("ev", Value::Str("add")), f("stream", Value::Str(stream.id))],
        )?;
        // A stepped prompt pass fills in chunks; a backend without one fills
        // the prompt whole.
        let mut stepped = false;
        loop {
            match self.backend.prefill_step(s, 0) {
                Ok(Some(true)) => {
                    stepped = true;
                    let done_rows = stream
                        .fill_at
                        .load(std::sync::atomic::Ordering::Relaxed)
                        .max(stream.cached)
                        .min(stream.prompt_len as u32);
                    progress(done_rows, stream.prompt_len as u32, stream.cached);
                }
                Ok(Some(false)) => {
                    stepped = true;
                    break;
                }
                Ok(None) => break,
                Err(Error::Cancelled) => {
                    // The host finishes a cancelled stream without the core.
                    self.backend.release(s);
                    return Err(Error::Cancelled);
                }
                Err(e) => return Err(e),
            }
        }
        if !stepped {
            match self.backend.prefill(s) {
                Ok(()) => {}
                Err(Error::Cancelled) => {
                    // The host finishes a cancelled stream without the core.
                    self.backend.release(s);
                    return Err(Error::Cancelled);
                }
                Err(e) => return Err(e),
            }
        }
        if let Some(d) = done {
            *d = true;
        }
        // Safety: the stream pointer, under the crate invariants.
        unsafe { self.open_after_prefill_with(s, OpenReach::Rule, hook) }
    }

    /// Whether the backend prefills several prompts in one pass
    /// (`add_streams` batches them). Upstream: `engine.zig:109  batchesPrompts`.
    pub fn batches_prompts(&self) -> bool {
        self.backend.has_prefill_many()
    }

    /// Whether `s` may join a batched prompt pass beside chunked fills: short,
    /// text only, nothing kept to resume from. Upstream: `open.zig:57  batchable`.
    ///
    /// # Safety
    ///
    /// `s` is a live stream.
    pub unsafe fn batchable(&self, s: *const Stream<'_>) -> bool {
        let n = self.backend.many_rows();
        // Safety: the caller's live stream.
        let x = unsafe { &*s };
        n > 0
            && x.prompt_len <= n as usize
            && x.reuse.saved.is_null()
    }

    /// Streams a backend prefills in one pass at most. Upstream: `open.zig:36
    /// pub const max_together`.
    pub const MAX_TOGETHER: usize = 16;

    /// `add_stream` for several streams, in one pass when the backend takes
    /// them; `errs[i]`: its error; `done[i]`: its prompt ran.
    /// Upstream: `open.zig:40  pub fn addStreams`.
    ///
    /// # Safety
    ///
    /// Every `s` per the crate invariants; on `Ok(())` each error is in `errs`,
    /// never returned.
    pub unsafe fn add_streams(
        &mut self,
        ss: &[*mut Stream<'a>],
        errs: &mut [Option<Error>],
        done: &mut [bool],
    ) {
        for x in errs.iter_mut() {
            *x = None;
        }
        for d in done.iter_mut() {
            *d = false;
        }
        if !self.backend.has_prefill_many()
            || ss.len() < 2
            || ss.len() > Engine::MAX_TOGETHER
        {
            return unsafe { self.add_each(ss, errs, done) };
        }
        self.reset_arena();
        for &s in ss {
            // Safety: the stream pointer.
            let id = unsafe { (*s).id };
            let _ = crate::trail::event(
                self,
                &[f("ev", Value::Str("add")), f("stream", Value::Str(id))],
            );
        }
        // one stream's refusal is its own: each goes alone
        let together = self.backend.prefill_many(ss).unwrap_or_default();
        if !together {
            return unsafe { self.add_each(ss, errs, done) };
        }
        for d in done.iter_mut() {
            *d = true;
        }
        for (i, &s) in ss.iter().enumerate() {
            // Safety: the stream pointer.
            if let Err(err) = unsafe { self.open_after_prefill_with(s, OpenReach::Rule, None) } {
                errs[i] = Some(err);
            }
        }
    }

    unsafe fn add_each(
        &mut self,
        ss: &[*mut Stream<'a>],
        errs: &mut [Option<Error>],
        done: &mut [bool],
    ) {
        for (i, &s) in ss.iter().enumerate() {
            let mut d = false;
            if let Err(err) = unsafe {
                self.add_stream_noted(s, None, &mut |_, _, _| {}, Some(&mut d))
            } {
                errs[i] = Some(err);
            }
            done[i] = d;
        }
    }

    /// One chunk of a stream's prompt pass (`first`: its opening); false while
    /// rows remain, true once the stream is opened and joins the next round.
    /// Upstream: `fillStream` / `fillStreamCommitted` (open.zig:159-175).
    ///
    /// # Safety
    ///
    /// As [`Engine::add_stream`].
    pub unsafe fn fill_stream(
        &mut self,
        s: *mut Stream<'a>,
        first: bool,
        max_rows: u32,
    ) -> Result<bool, Error> {
        // Safety: the stream pointer, under the crate invariants.
        unsafe { self.fill_stream_committed_with(s, first, None, max_rows) }
    }

    /// [`Engine::fill_stream`] with `max_rows` (0: the engine's own cut).
    ///
    /// # Safety
    ///
    /// As [`Engine::add_stream`].
    pub unsafe fn fill_stream_committed(
        &mut self,
        s: *mut Stream<'a>,
        first: bool,
        max_rows: u32,
    ) -> Result<bool, Error> {
        unsafe { self.fill_stream_committed_with(s, first, None, max_rows) }
    }

    /// `fill_stream_committed` with the admission handoff hook.
    ///
    /// # Safety
    ///
    /// As [`Engine::add_stream`].
    pub unsafe fn fill_stream_committed_with(
        &mut self,
        s: *mut Stream<'a>,
        first: bool,
        hook: Option<&mut dyn FnMut()>,
        max_rows: u32,
    ) -> Result<bool, Error> {
        self.reset_arena();
        if first {
            // Safety: the stream pointer, under the crate invariants.
            let id = unsafe { (*s).id };
            crate::trail::event(
                self,
                &[f("ev", Value::Str("add")), f("stream", Value::Str(id))],
            )?;
        }
        match self.backend.prefill_step(s, max_rows) {
            Ok(Some(true)) => return Ok(false),
            Ok(Some(false)) => {}
            Ok(None) => match self.backend.prefill(s) {
                Ok(()) => {}
                Err(Error::Cancelled) => {
                    // The host finishes a cancelled stream without the core.
                    self.backend.release(s);
                    return Err(Error::Cancelled);
                }
                Err(e) => return Err(e),
            },
            Err(Error::Cancelled) => {
                // The host finishes a cancelled stream without the core.
                self.backend.release(s);
                return Err(Error::Cancelled);
            }
            Err(e) => return Err(e),
        }
        // Safety: the stream pointer, under the crate invariants.
        unsafe { self.open_after_prefill_with(s, OpenReach::Rule, hook)? };
        Ok(true)
    }

    /// The first token's draw: among the grammar's allowed tokens when the
    /// stream has one that constrains it. Upstream: `engine.zig  drawFirst`.
    pub(crate) unsafe fn draw_first(
        &mut self,
        s: *mut Stream<'a>,
        position: u64,
    ) -> Result<u64, Error> {
        // Safety: the stream pointer.
        let grammar = unsafe { (*s).grammar };
        let Some(g) = grammar else {
            return self.backend.first(s, position);
        };
        // Safety: the constraint belongs to the stream and is live.
        let mask = unsafe { &mut *g }.next()?;
        let Some(bits) = mask else {
            return self.backend.first(s, position);
        };
        self.backend.first_masked(s, position, &bits)
    }

    /// The first drafts' depth for `reach`. Upstream: `open.zig:142
    /// pub fn firstDepth`.
    pub(crate) fn first_depth(
        &mut self,
        s: *mut Stream<'a>,
        reach: OpenReach,
    ) -> Result<u32, Error> {
        // Safety: the stream pointer.
        let mut who = unsafe { windows::who(s) };
        who.draft_room -= 1; // the first token takes one of the room
        let probe = windows::probe(self);
        let d = if reach == OpenReach::Head && self.cfg.node_probabilities {
            self.rule.head_depth(&who, None, probe)?
        } else {
            self.rule.depth(who)?
        };
        let d = if self.cfg.shared_mtp_cap > 0 && !self.live.is_empty() {
            d.min(i64::from(self.cfg.shared_mtp_cap))
        } else {
            d
        };
        Ok(d as u32)
    }

    /// After the prompt pass: the first token drawn and committed, the first
    /// drafts asked; the stream joins the rounds. Upstream: `open.openedCommitted`
    /// (open.zig:84).
    ///
    /// # Safety
    ///
    /// As [`Engine::add_stream`].
    pub(crate) unsafe fn open_after_prefill_with(
        &mut self,
        s: *mut Stream<'a>,
        reach: OpenReach,
        hook: Option<&mut dyn FnMut()>,
    ) -> Result<(), Error> {
        // Safety: the stream pointer, under the crate invariants.
        let stream = unsafe { &mut *s };
        if self.backend.first_before_draft() && self.cfg.family_mtp && stream.drafts {
            return crate::open_first::opened(self, s, reach, hook);
        }
        if stream.is_cancelled() {
            // Cancelled in its last chunk: no first token.
            self.backend.release(s);
            return Err(Error::Cancelled);
        }
        stream.context.truncate(stream.prompt_len);
        stream.rows.clear();
        stream.pending = None;
        stream.cache_len = stream.prompt_len as u64;
        let position: u64 = stream.prompt_len as u64;
        // Safety: the stream pointer.
        let drawn = unsafe { self.draw_first(s, position) }?;
        let mut feed = Feed::Handle(drawn);
        // Safety: the stream pointer.
        if let Some(t) = self.forced_next(s)? {
            feed = Feed::Value(t);
        }
        let mut asked: Option<u32> = None;
        if self.cfg.family_mtp && stream.drafts {
            // the head reads the prompt's last row and the first token, and
            // drafts the one after it
            let wanted = self.first_depth(s, reach)?;
            let base = DraftRequest {
                first: Some(feed),
                rows: None,
                start: stream.prompt_len as u64,
                position: position + 1,
                ..DraftRequest::new(s, &[], stream.prompt_len as u64, position + 1, wanted)
            };
            let requests = crate::root_copy::prepare(self, &[base])?;
            let d = requests[0].depth;
            asked = Some(d);
            self.backend.draft_in(&requests[0..1])?;
            // Safety: the stream pointer.
            let stream = unsafe { &mut *s };
            let held_depth = if self.backend.proposals() {
                stream.proposal_depth.unwrap_or(d)
            } else {
                d
            };
            stream.drop_held();
            stream.next = Some(Held {
                count: held_depth,
                ..Held::default()
            });
            if held_depth > 0 && self.backend.has_tree() {
                if let Some(held) = self.backend.tree(s)? {
                    // Safety: the stream pointer.
                    unsafe {
                        (*s).next = Some(held);
                    }
                }
            }
        } else if self.cfg.pipelined && stream.logprobs.is_none() && stream.grammar.is_none() {
            // A pipelined stream queues its next draw ahead; a grammar's rows
            // take the verify window instead (open.zig:121).
            self.queue_next(s, feed)?;
        }
        let value = self.read_feed(feed)?;
        // Safety: the stream pointer.
        let (id, wants_rows) = unsafe {
            let x = &*s;
            (x.id, x.logprobs.is_some())
        };
        if let Some(d) = asked {
            crate::trail::event(
                self,
                &[
                    f("ev", Value::Str("draft")),
                    f("stream", Value::Str(id)),
                    f("depth", Value::Int(d as i64)),
                    f("position", Value::Int((position + 1) as i64)),
                    f("follow", Value::U32s(&[value])),
                    f("rows", Value::Null),
                ],
            )?;
        }
        if self.log.is_some() {
            let first = match feed {
                Feed::Handle(_) => value,
                Feed::Value(_) => self.backend.read(drawn)?,
            };
            crate::trail::event(
                self,
                &[
                    f("ev", Value::Str("first")),
                    f("stream", Value::Str(id)),
                    f("position", Value::Int(position as i64)),
                    f("drawn", Value::Int(first as i64)),
                    f("token", Value::Int(value as i64)),
                ],
            )?;
        }
        let mut first_row = [LogprobRow::default(); 1];
        if wants_rows {
            first_row[0] = self.backend.first_row(s)?.for_token(value);
        }
        let rows: &[LogprobRow] = if wants_rows { &first_row } else { &[] };
        // Safety: the stream pointer.
        unsafe {
            let x = &mut *s;
            x.commit(&[value], rows)?;
            x.pending = Some(value);
        }
        // Safety: the stream's finish flag.
        if unsafe { (*s).finished } {
            // The host will not discard a finished stream if tracing fails:
            // upstream's `defer e.release(s)` releases it on every return.
            let traced = (|| {
                crate::trail::resolve(self)?;
                crate::trail::finish(self, s)?;
                Ok(())
            })();
            self.release(s);
            return traced;
        }
        crate::trail::resolve(self)?;
        self.live.push(s);
        Ok(())
    }

    /// Compatibility wrapper for the default `Rule` reach.
    ///
    /// # Safety
    ///
    /// As [`Engine::add_stream`].
    #[allow(dead_code)]
    unsafe fn open_after_prefill(&mut self, s: *mut Stream<'a>) -> Result<(), Error> {
        // Safety: the stream pointer.
        unsafe { self.open_after_prefill_with(s, OpenReach::Rule, None) }
    }

    /// A stream whose prompt runs in pieces between rounds: its first piece and
    /// begin outcome. Upstream: `Engine.beginStream` (`pieces.zig:15`).
    ///
    /// # Safety
    ///
    /// `s` is a live, boxed stream this engine adopts.
    pub unsafe fn begin_stream(
        &mut self,
        s: *mut Stream<'a>,
    ) -> Result<crate::backend::Begun, Error> {
        crate::pieces::begin_stream(self, s)
    }

    /// Prompt rows `[start, end)` of a begun stream (`save`: the prompt's
    /// snapshot right after them). Upstream: `Engine.piece` (`pieces.zig:24`).
    ///
    /// # Safety
    ///
    /// As [`Engine::begin_stream`].
    pub unsafe fn piece(
        &mut self,
        s: *mut Stream<'a>,
        start: u64,
        end: u64,
        save: bool,
    ) -> Result<(), Error> {
        crate::pieces::piece(self, s, start, end, save)
    }

    /// A round's pieces of several streams in one backend call when
    /// `Config::piece_runs` holds. Upstream: `Engine.pieces` (`pieces.zig:30`).
    ///
    /// # Safety
    ///
    /// As [`Engine::begin_stream`].
    pub unsafe fn pieces(&mut self, list: &[crate::backend::Piece<'a>]) -> Result<(), Error> {
        crate::pieces::pieces(self, list)
    }

    /// A round's finished prompts before their `finish_stream` calls when
    /// `Config::replay_runs` holds. Upstream: `Engine.prepareFinals`.
    ///
    /// # Safety
    ///
    /// As [`Engine::begin_stream`].
    pub unsafe fn prepare_finals(&mut self, streams: &[*mut Stream<'a>]) -> Result<(), Error> {
        crate::pieces::prepare_finals(self, streams)
    }

    /// A begun stream's prompt is in: first token and drafts.
    /// Upstream: `Engine.finishStream` (`pieces.zig:44`).
    ///
    /// # Safety
    ///
    /// As [`Engine::begin_stream`].
    pub unsafe fn finish_stream(&mut self, s: *mut Stream<'a>) -> Result<(), Error> {
        crate::pieces::finish_stream(self, s)
    }

    /// A round's finished prompts as `finish_stream`, joined ones' first drafts
    /// in one call when `Config::join_drafts` holds; returns how many joined.
    /// Upstream: `Engine.finishStreams` (`pieces.zig:59`).
    ///
    /// # Safety
    ///
    /// As [`Engine::begin_stream`].
    pub unsafe fn finish_streams(
        &mut self,
        streams: &[*mut Stream<'a>],
        errs: &mut [Option<Error>],
    ) -> Result<usize, Error> {
        crate::pieces::finish_streams(self, streams, errs)
    }

    /// A stream another driver prefilled and drew `token` for: drafts asked, the
    /// token committed, rounds from here. Upstream: `adoptPrefilled` (engine.zig:133).
    ///
    /// Safety: as `add_stream`.
    ///
    /// # Safety
    ///
    /// As `add_stream`.
    pub unsafe fn adopt_prefilled(&mut self, s: *mut Stream<'a>, token: u32) -> Result<(), Error> {
        self.reset_arena();
        // Safety: the stream pointer.
        let stream = unsafe { &mut *s };
        stream.context.truncate(stream.prompt_len);
        stream.pending = None;
        stream.cache_len = stream.prompt_len as u64;
        if self.cfg.family_mtp && stream.drafts {
            // Safety: the stream pointer.
            let who = unsafe { windows::who(s) };
            let d = self.rule.depth(who)? as u32;
            let mut request =
                DraftRequest::new(s, &[], stream.prompt_len as u64, stream.prompt_len as u64 + 1, d);
            request.first = Some(Feed::Value(token));
            self.backend.draft_in(&[request])?;
            let held_depth = if self.backend.proposals() {
                stream.proposal_depth.unwrap_or(d)
            } else {
                d
            };
            stream.drop_held();
            stream.next = Some(Held { count: held_depth, ..Held::default() });
            if held_depth > 0 {
                if let Some(held) = self.backend.tree(s)? {
                    stream.next = Some(held);
                }
            }
        }
        if stream.logprobs.is_some() {
            // Another driver's prompt pass gives no first row.
            return Err(Error::LogprobsUnsupported);
        }
        stream.commit(&[token], &[])?;
        stream.pending = Some(token);
        if stream.finished {
            self.release(s);
            return Ok(());
        }
        self.live.push(s);
        Ok(())
    }

    /// Take over a stream another driver decoded so far: its cache settled,
    /// `pending` and `cache_len` set, no drafts held. Upstream: `adopt`.
    ///
    /// Safety: as `add_stream`.
    ///
    /// # Safety
    ///
    /// `s` is a live, boxed stream this engine owns from its admission until
    /// its release (the crate's invariants, lib.rs).
    pub unsafe fn adopt(&mut self, s: *mut Stream<'a>) -> Result<(), Error> {
        self.live.push(s);
        Ok(())
    }

    /// Give a live stream to another driver between rounds, its round state
    /// dropped (adopt takes it back). Upstream: `handover.detach`.
    ///
    /// # Safety
    ///
    /// `s` is a live, boxed stream this engine adopted.
    pub unsafe fn detach(&mut self, s: *mut Stream<'a>) -> bool {
        // Safety: the stream pointer.
        let stream = unsafe { &mut *s };
        if stream.inflight.is_some()
            || stream.finished
            || (stream.paused && self.preempt.holds(unsafe { &*s }))
        {
            return false;
        }
        let Some(i) = self.live.iter().position(|&x| x == s) else {
            return false;
        };
        self.live.remove(i);
        self.late.cancel(s);
        stream.drop_round_state();
        true
    }

    /// Release a cancelled stream between rounds: no pending draws or drafts.
    /// Upstream: `discard` (engine.zig:160).
    ///
    /// Safety: `s` must be one this engine adopted.
    ///
    /// # Safety
    ///
    /// As `add_stream`.
    pub unsafe fn discard(&mut self, s: *mut Stream<'a>) {
        // Safety: the stream pointer.
        unsafe {
            (*s).finished = true;
            (*s).reason = stream::Reason::Cancelled;
        }
        if let Some(i) = self.live.iter().position(|&x| x == s) {
            self.live.remove(i);
        }
        self.release(s);
        // Its release may have ended another (a backend's paused stream that
        // could not move); tracing failure cannot interrupt cleanup.
        let _ = crate::handover::sweep(self);
    }

    /// One round for every live stream (Python `_family_step`).
    /// Upstream: `step` (engine.zig:173).
    pub fn step(&mut self) -> Result<(), Error> {
        self.reset_arena();
        crate::trail::event(
            self,
            &[f("ev", Value::Str("step")), f("index", Value::Int(self.steps as i64))],
        )?;
        self.steps += 1;
        crate::preempt::readmit(self)?;
        let arena = self.arena();
        // Safety: every live pointer, under the crate invariants.
        let mut live: Vec<*mut Stream<'a>> = self
            .live
            .iter()
            .copied()
            .filter(|&s| unsafe { !(*s).finished && !(*s).paused })
            .collect();
        if live.len() > 1 && self.cfg.family_streams {
            // A shared round is synchronous: a stream that ran a step ahead lands
            // its queued token first.
            for &s in &live {
                // Safety: the stream pointer.
                if unsafe { (*s).inflight.is_some() } {
                    self.land_inflight(s)?;
                }
            }
            live.retain(|&s| unsafe { !(*s).finished });
        }
        self.alone = live.len() == 1;
        if !self.alone {
            for &s in &live {
                // Safety: the stream pointer.
                unsafe {
                    (*s).shared_round = true;
                }
            }
        }
        if live.len() > 1 && self.cfg.family_streams {
            let chosen = self.take_turns(&live)?;
            self.shared_rounds += 1;
            for &s in &chosen {
                // Safety: the stream pointer.
                unsafe {
                    (*s).served = Some(self.shared_rounds);
                }
            }
            self.round_streams(&chosen)?;
        } else {
            for &s in &live {
                // Safety: the stream pointer.
                let (windowed, logprobs, drafts) = unsafe {
                    let x = &*s;
                    (
                        (self.cfg.family_mtp && x.drafts)
                            || !self.cfg.pipelined
                            || x.logprobs.is_some()
                            // logprobs and grammars take verify windows
                            // (engine.zig:157)
                            || x.grammar.is_some(),
                        x.logprobs.is_some(),
                        x.drafts,
                    )
                };
                let r = if windowed {
                    self.family_round(s, None)?
                } else {
                    self.pipelined_round(s)?
                };
                // Safety: the stream pointer.
                if r.rows > 0 {
                    unsafe {
                        let x = &mut *s;
                        x.min_rows = if x.min_rows == 0 {
                            r.rows
                        } else {
                            x.min_rows.min(r.rows)
                        };
                    }
                }
                let _ = (logprobs, drafts);
                let _ = arena;
            }
        }
        crate::trail::resolve(self)?;
        // Sweep finished streams until none remain: a release may end a peer
        // (engine.zig:163 e.sweep), so one pass over the live list is not
        // enough (engine_sweep_test.zig:22).
        crate::handover::sweep(self)?;
        crate::trail::state(self)?;
        Ok(())
    }

    /// Least recently served streams within the stream and row limits, never
    /// cutting pending or forced rows. Upstream: `takeTurns` (engine.zig:225).
    fn take_turns(&mut self, live: &[*mut Stream<'a>]) -> Result<Vec<*mut Stream<'a>>, Error> {
        let arena = self.arena();
        // Safety: the live pointers.
        let served = |s: *mut Stream<'a>| -> i64 {
            unsafe { (*s).served.map(|v| v as i64).unwrap_or(-1) }
        };
        let mut order: Vec<usize> = (0..live.len()).collect();
        order.sort_by(|&x, &y| {
            let sx = served(live[x]);
            let sy = served(live[y]);
            sx.cmp(&sy).then(x.cmp(&y))
        });
        let mut chosen: Vec<usize> = Vec::new();
        let mut rows: u64 = 0;
        for i in order {
            // Safety: the stream pointer.
            let need: u64 = unsafe {
                let s = &*live[i];
                if s.drafts {
                    self.cfg.base_width.min(self.cfg.batch_rows).min(1 + s.force.len() as u32) as u64
                } else {
                    1
                }
            };
            if chosen.len() == self.cfg.batch_streams as usize {
                break;
            }
            if !chosen.is_empty() && rows + need > self.cfg.batch_rows as u64 {
                continue;
            }
            chosen.push(i);
            rows += need;
        }
        chosen.sort_unstable();
        let out: Vec<*mut Stream<'a>> = chosen.iter().map(|&i| live[i]).collect();
        if self.log.is_some() {
            let ids: Vec<Value<'_>> = out
                .iter()
                .map(|&s| Value::Str(unsafe { (*s).id }))
                .collect();
            crate::trail::event(
                self,
                &[
                    f("ev", Value::Str("turns")),
                    f("streams", Value::List(arena.alloc_slice_copy(&ids))),
                ],
            )?;
        }
        Ok(out)
    }

    /// One stream's round: verify pending and drafted tokens together, keep drafts
    /// to the first mismatch. Upstream: `familyRound` (engine.zig:262).
    fn family_round(
        &mut self,
        s: *mut Stream<'a>,
        copied: Option<windows::Copy>,
    ) -> Result<Result_, Error> {
        self.clock.start();
        self.flush_late()?;
        // Safety: the stream pointer.
        let priced = unsafe { (*s).priced.take() };
        let mut plans = [self.plan_one(s, copied)?];
        if plans[0].kind == Kind::Head
            && (self.cfg.node_probabilities
                || self.trim.is_some()
                || lone_costs::enabled(self, &plans[0]))
        {
            windows::allocate(self, &mut plans)?;
        }
        // The grammar walks the plan's rows before the window is built
        // (engine.zig:214's `win.constrain` after the plan and its allocation).
        crate::grammar_parallel::constrain(self, &mut plans)?;
        let plan_kind = plans[0].kind;
        let plan_recalled = plans[0].recalled;
        let plan_parents = plans[0].parents.is_some();
        let plan_lanes = plans[0].lanes.is_some();
        let plan_position = plans[0].position;
        let plan_cost_probe_rows = plans[0].cost_probe_rows;
        let plan_lone = lone_costs::enabled(self, &plans[0]);
        let plan = &plans[0];
        let early = self.cfg.family_mtp
            && unsafe { (*s).drafts }
            && plan_kind != Kind::Forced
            && self.cfg.speculate_early
            && !plan_parents
            // a grammar's rows are walked, never speculatively drafted
            // (engine.zig:216)
            && unsafe { (*s).grammar.is_none() };
        let window = windows::build(self, plan, early)?;
        let rows = window.rows();
        let arena = self.arena();
        let out_sampled: &'static mut [u32] = arena.alloc_slice_fill_default(rows);
        let out_drafts: &'static mut [u32] = arena.alloc_slice_fill_default(rows - 1);
        // Safety: the stream pointer.
        let wants_rows = unsafe { (*s).logprobs.is_some() };
        let out_rows: &'static mut [LogprobRow] =
            if wants_rows { arena.alloc_slice_fill_default(rows) } else { &mut [] };
        let mut verified = [Verified {
            sampled: out_sampled,
            drafts: out_drafts,
            rows: out_rows,
        }];
        if !crate::outgrown::one(self, s, &plans[0], &[window], &mut verified)? {
            return Ok(Result_ { rows: 0, keep: 0 });
        }
        // The 'static muts move back out, so the round can read what the backend
        // wrote without borrowing the local.
        let [Verified { sampled: o_sampled, drafts: o_drafts, rows: o_rows }] = verified;
        let tokens = windows::tokens(
            self,
            &window,
            &Verified { sampled: o_sampled, drafts: o_drafts, rows: o_rows },
        );
        let parents = windows::row_parents(self, &window)?;
        let sampled: &'static [u32] = o_sampled;
        let rows_lp: &'static [LogprobRow] = o_rows;
        let positions = window.positions;
        let o = self.conclude(
            s,
            plan_kind,
            plan_recalled,
            plan_parents,
            plan_lanes,
            plan_position,
            plan.forced,
            plan.branch_from,
            plan.context_copy,
            plan.copy_trusted,
            plan.tried,
            plan.graft_recalled,
            plan.lanes,
            sampled,
            rows_lp,
            tokens,
            parents,
            positions,
        )?;
        if o.path.len() < rows || plan_parents || self.backend.keep_full_lone() {
            self.backend.keep(&[window], &[o.path])?;
        }
        // Safety: the stream pointer.
        let held_levels = unsafe { (*s).held_levels };
        let timed_copy = self.cfg.family_mtp
            && unsafe { (*s).drafts }
            && crate::lone_copy::records(self, unsafe { &*s }, plan_kind);
        let verified_ms = if timed_copy {
            Some(self.clock.elapsed_ms(Mark::Cost))
        } else {
            None
        };
        if self.cfg.family_mtp && unsafe { (*s).drafts } {
            if early && o.cut.is_none() {
                // Safety: the stream pointer.
                let who = unsafe { windows::who(s) };
                let probe = windows::probe(self);
                let d = self.rule.head_depth(&who, None, probe)? as u32;
                let mut request = DraftRequest::new(s, o.follow, plan_position, unsafe {
                    (*s).cache_len + 1
                }, d);
                request.early = true;
                request.rows = Some(o.path);
                self.ask_drafts(&mut [request])?;
            } else {
                if early {
                    self.backend.unspeculate(s)?;
                }
                self.draft_late(s, plan_position, o.follow, o.path, None)?;
            }
            if self.cfg.timed
                && (plan_kind == Kind::Head || (plan_kind == Kind::None && self.cfg.plain_guard))
            {
                let ms = self.clock.elapsed_ms(Mark::Cost);
                // Safety: the stream pointer.
                let first = unsafe { (*s).rounds == 1 };
                crate::trail::event(
                    self,
                    &[
                        f("ev", Value::Str("cost")),
                        f("stream", Value::Str(unsafe { (*s).id })),
                        f("drafts", Value::Int((rows - 1) as i64)),
                        f("init", Value::Bool(first)),
                        f("ms", crate::events::bits(ms)),
                    ],
                )?;
                // Safety: the stream pointer.
                let who = unsafe { windows::who(s) };
                self.rule.observe_cost(
                    rows as i64 - 1,
                    ms,
                    first,
                    Some(lone_costs::marked(who, plan_lone)),
                )?;
                // Safety: the stream pointer.
                lone_costs::observe(unsafe { &mut *s }, plan_cost_probe_rows, rows, ms);
            }
        }
        if self.cfg.copy_guard {
            crate::lone_copy::time(self, s, plan_kind, rows, verified_ms)?;
        }
        // Safety: the stream pointer.
        let (graft_room, rounds) = unsafe { ((*s).graft_room, (*s).rounds) };
        if graft_room.is_some() && rounds > 1 {
            // The stream's round time beyond its window and head levels, for the
            // lane planner.
            if let Some(w) = self.cfg.lane_costs.get(rows as i64) {
                let over =
                    self.clock.elapsed_ms(Mark::Cost) - w - self.cfg.mtp_step_ms * held_levels as f64;
                // Safety: the stream pointer.
                unsafe {
                    let s = &mut *s;
                    let kept = if plan_lanes && plan_parents {
                        &mut s.tree_over
                    } else {
                        &mut s.round_over
                    };
                    *kept = match *kept {
                        Some(x) => Some(x + 0.25 * (over - x)),
                        None => Some(over),
                    };
                }
            }
            // The pick that shaped this round, priced from its own measured rounds
            // next time.
            if let Some((choice, ms)) = priced {
                // Safety: the stream pointer.
                unsafe {
                    (*s).measured[choice].add(self.clock.elapsed_ms(Mark::Cost) - ms);
                }
            }
        }
        if plan_kind == Kind::Head {
            let ms = self.clock.elapsed_ms(Mark::Overhead);
            crate::trail::event(
                self,
                &[
                    f("ev", Value::Str("overhead")),
                    f("streams", Value::Int(1)),
                    f("rows", Value::Int(rows as i64)),
                    f("ms", crate::events::bits(ms)),
                ],
            )?;
            self.rule
                .observe_overhead(1, rows as u64, ms, unsafe { (*s).sampling.is_some() }, 0.0)?;
        }
        Ok(Result_ { rows: rows as u32, keep: o.path.len() as u32 })
    }

    /// The stream windows of a shared round in one forward, then each verified,
    /// committed and drafted on its own. Upstream: `roundStreams` (engine.zig:315).
    fn round_streams(&mut self, entries: &[*mut Stream<'a>]) -> Result<(), Error> {
        crate::shared_round::run(self, entries)
    }

    /// Commit the target-sampled path (after the thinking budget's cut), each token
    /// with its path row's logprob row. Upstream: `conclude` (engine.zig:368).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conclude(
        &mut self,
        s: *mut Stream<'a>,
        kind: Kind,
        recalled: bool,
        parents_present: bool,
        lanes_present: bool,
        _position: u64,
        forced: &'static [u32],
        branch_from: u32,
        context_copy: bool,
        copy_trusted: bool,
        tried: bool,
        graft_recalled: &'static [bool],
        lanes: Option<*const shape::Shape>,
        sampled: &'static [u32],
        rows_lp: &'static [LogprobRow],
        tokens: &'static [u32],
        parents: &'static [i32],
        _positions: &'static [u64],
    ) -> Result<Outcome, Error> {
        let arena = self.arena();
        // Safety: the stream pointer, held once at a time through the phases.
        let rows = tokens.len();
        let mut path: &'static [u32];
        let mut committed: Vec<u32> = Vec::new();
        if kind == Kind::Forced {
            path = arena.alloc_slice_fill_with(rows, |i| i as u32);
            committed.extend_from_slice(forced);
            // Safety: popForce reads the stream's own queue.
            let tail = unsafe { (*s).pop_force() }.unwrap_or(sampled[rows - 1]);
            committed.push(tail);
        } else {
            path = arena.alloc_slice_copy(&crate::accept::accept_path(tokens, parents, sampled));
            for &r in &path[1..] {
                committed.push(tokens[r as usize]);
            }
            committed.push(sampled[path[path.len() - 1] as usize]);
            if rows > 1 {
                let kept = path.len() - 1;
                self.drafted += rows as u64 - 1;
                self.accepted += kept as u64;
                // Safety: the stream's own counters.
                unsafe {
                    let x = &mut *s;
                    x.drafted += rows as u64 - 1;
                    x.accepted += kept as u64;
                }
                if kind == Kind::Copy {
                    // Safety: the stream's copy history, recall reader or
                    // proposer observation.
                    let e_ref: &Engine<'a> = unsafe { &*(self as *const Engine<'a>) };
                    windows::observe_copied(e_ref, unsafe { &mut *s }, recalled, kept, rows - 1);
                    if self.alone {
                        // Safety: the copy ramp.
                        unsafe {
                            let x = &mut *s;
                            let width = x.copy_width.unwrap_or(self.cfg.first_copy);
                            x.copy_width = Some(if kept == rows - 1 {
                                self.cfg.max_copy.min(2 * width + 1)
                            } else {
                                self.cfg.first_copy
                            });
                        }
                    }
                } else if kind == Kind::Head {
                    // Safety: the tree observation.
                    unsafe {
                        let x = &mut *s;
                        if let (Some(l), true) = (lanes, x.odds.is_some()) {
                            x.observe_lanes(&*l, path);
                        }
                    }
                    let ds = crate::accept::depths(parents)?;
                    let chain: &[u32] = if branch_from > 0 {
                        &ds[..branch_from as usize]
                    } else {
                        &ds
                    };
                    let mut chain_kept: usize = 0;
                    for &r in &path[1..] {
                        chain_kept += usize::from(branch_from == 0 || r < branch_from);
                    }
                    // Safety: the depth-rule observation.
                    let who = unsafe { windows::who(s) };
                    self.rule.observe_depth(
                        who,
                        chain.iter().copied().max().unwrap_or(0) as i64,
                        chain_kept as i64,
                    )?;
                }
                let mut kept_branch: u64 = 0; // the context's graft rows kept, then Recall's
                let mut kept_recall: u64 = 0;
                let mut recall_rows: u64 = 0;
                if branch_from > 0 && (branch_from as usize) < rows {
                    let recall_row = |r: usize| -> bool {
                        if branch_from == 0 || r < branch_from as usize {
                            return false;
                        }
                        let i = r - branch_from as usize;
                        i < graft_recalled.len() && graft_recalled[i]
                    };
                    // Safety: the branch counters, the proposer's observation
                    // (engine.zig:321) and the context copy's anchor (engine.zig:323).
                    unsafe {
                        (*s).branch_rows += rows as u64 - branch_from as u64;
                    }
                    for r in branch_from as usize..rows {
                        if recall_row(r) {
                            recall_rows += 1;
                        }
                    }
                    for &r in &path[1..] {
                        if r >= branch_from {
                            if recall_row(r as usize) {
                                kept_recall += 1;
                            } else {
                                kept_branch += 1;
                            }
                        }
                    }
                    // Safety: the stream's own branch counters and context-copy
                    // observation.
                    unsafe {
                        (*s).branch_accepted += kept_branch + kept_recall;
                    }
                    if context_copy {
                        // Safety: the proposer's observation (engine.zig:321).
                        unsafe {
                            let x = &mut *s;
                            if let Some(pr) = x.proposer.as_deref_mut() {
                                pr.observe(
                                    (rows - branch_from as usize) as i64,
                                    kept_branch as i64,
                                );
                            }
                        }
                        // a copy whose anchor row landed: its kept run, and
                        // whether it broke before its end
                        let anchor = parents[branch_from as usize];
                        if anchor <= 0 || path.contains(&(anchor as u32)) {
                            // Safety: the stream's context-copy observation.
                            unsafe {
                                windows::observe_copy(
                                    self,
                                    s,
                                    copy_trusted,
                                    kept_branch,
                                    rows as u64 - branch_from as u64,
                                );
                            }
                        }
                    }
                }
                if tried {
                    // grafting nothing is the context's miss; rows Recall
                    // grafted count for Recall alone (engine.zig:327)
                    let grafted: u64 = if branch_from > 0 {
                        rows as u64 - branch_from as u64
                    } else {
                        0
                    };
                    if grafted == 0 || grafted > recall_rows {
                        let tried_f: f64 = (grafted - recall_rows).max(1) as f64;
                        // Safety: the graft hit EMA.
                        unsafe {
                            let x = &mut *s;
                            x.graft_hit = 0.75 * x.graft_hit
                                + 0.25 * kept_branch as f64 / tried_f;
                        }
                    }
                    if recall_rows > 0 {
                        let share = kept_recall as f64 / recall_rows as f64;
                        // Safety: the Recall hit EMA.
                        unsafe {
                            let x = &mut *s;
                            x.recall_hit = 0.75 * x.recall_hit + 0.25 * share;
                        }
                    }
                }
            }
            // Safety: its own rounds set the bar a Recall copy must beat.
            if kind != Kind::Copy {
                unsafe {
                    if let Some(r) = (*s).recall.as_mut() {
                        let r: &mut crate::recall::Reader = &mut **r;
                        r.note_head(path.len());
                    }
                }
            }
        }
        // Safety: the thinking budget's cut, over the committed tail.
        let (budget_cut, loop_cut);
        {
            let x = unsafe { &*s };
            budget_cut = x.think_cut(&committed);
            loop_cut = stream::loop_cut(x, &committed);
        }
        let loop_wins = match loop_cut {
            Some(c) => budget_cut.is_none_or(|b| c < b),
            None => false,
        };
        let mut cut: Option<usize> = None;
        if loop_wins {
            let c = loop_cut.unwrap();
            cut = Some(c);
            path = &path[..c + 1];
            committed.truncate(c + 1);
        } else if let Some(c) = budget_cut {
            cut = Some(c);
            path = &path[..c + 1];
            committed.truncate(c);
            // Safety: startClose writes the stream's close queue.
            let close = unsafe { (*s).start_close() };
            committed.push(close);
        }
        // Safety: rounds and the commit itself.
        unsafe {
            (*s).rounds += 1;
        }
        let mut committed_rows: &'static [LogprobRow] = &[];
        if !rows_lp.is_empty() {
            let out: &'static mut [LogprobRow] = arena.alloc_slice_fill_default(committed.len());
            for (r, (&t, row)) in out
                .iter_mut()
                .zip(committed.iter().zip(path[..committed.len()].iter()))
            {
                *r = rows_lp[*row as usize].for_token(t);
            }
            committed_rows = out;
        }
        // Safety: the commit.
        let landed = unsafe { (*s).commit(&committed, committed_rows)? };
        let got: &'static [u32] = arena.alloc_slice_copy(&committed[..landed]);
        // Safety: the finished trim.
        unsafe {
            if (*s).finished && got.len() < path.len() {
                path = &path[..got.len() + 1];
            }
        }
        if self.cfg.root_copies {
            // Safety: the stream pointer.
            unsafe {
                (*s).root_copy_miss = kind == Kind::Copy && path.len() < rows;
            }
        }
        let keep = path.len();
        // Safety: cache_len and pending.
        unsafe {
            let x = &mut *s;
            x.cache_len += keep as u64;
            x.pending = Some(committed[keep - 1]);
        }
        let chain = crate::accept::is_chain(parents);
        crate::trail::event(
            self,
            &[
                f("ev", Value::Str("round")),
                f("stream", Value::Str(unsafe { (*s).id })),
                f("kind", Value::Str(kind.name())),
                f("window", Value::U32s(tokens)),
                f(
                    "parents",
                    if chain {
                        Value::Null
                    } else {
                        Value::I32s(parents)
                    },
                ),
                f("positions", Value::U64s(_positions)),
                f("sampled", Value::U32s(sampled)),
                f("forced", Value::U32s(forced)),
                f("path", Value::U32s(path)),
                f("got", Value::U32s(got)),
                f("cut", cut.map(|c| Value::Int(c as i64)).unwrap_or(Value::Null)),
            ],
        )?;
        if let Some(t) = self.trim.as_deref_mut() {
            if kind != Kind::Forced {
                let chain = parents.is_empty() || crate::accept::is_chain(parents);
                let bonus = sampled[path[path.len() - 1] as usize];
                let stream: *mut Stream<'static> = unsafe { std::mem::transmute(s) };
                let held_parents: Option<&'static [i32]> = if chain {
                    None
                } else {
                    Some(unsafe { std::mem::transmute::<&[i32], &'static [i32]>(parents) })
                };
                t.commit(crate::trim::Commit {
                    stream,
                    drafted: kind == Kind::Head,
                    rows: tokens.len() as u32,
                    parents: held_parents,
                    path,
                    bonus,
                })?;
            }
        }
        let _ = (parents_present, lanes_present);
        Ok(Outcome {
            got,
            path,
            cut,
            follow: arena.alloc_slice_copy(&committed[..keep]),
        })
    }

    /// Read the kept rows with their following tokens and ask the head for the next
    /// round's drafts. Upstream: `draftLate` (engine.zig:453).
    pub(crate) fn draft_late(
        &mut self,
        s: *mut Stream<'a>,
        start: u64,
        follow: &'static [u32],
        path: &'static [u32],
        budget: Option<i64>,
    ) -> Result<(), Error> {
        // Safety: the stream pointer.
        let who = unsafe { windows::who(s) };
        let probe = windows::probe(self);
        let d = self.rule.head_depth(&who, budget, probe)? as u32;
        let mut request = DraftRequest::new(s, follow, start, unsafe { (*s).cache_len + 1 }, d);
        request.rows = Some(path);
        let deferred = self.backend.defer_lone_draft() && self.alone;
        if !self.late.put(deferred, &request) {
            self.ask_drafts(&mut [request])?;
        }
        Ok(())
    }

    /// Flush a lone draft deferred to this host step (`late_draft.zig flush`).
    #[allow(clippy::unnecessary_cast)]
    pub(crate) fn flush_late(&mut self) -> Result<(), Error> {
        if !self.late.has_request() {
            return Ok(());
        }
        let mut late = std::mem::take(&mut self.late);
        let live = self.live.clone();
        let res = late.flush(&live, |r| {
            let req = DraftRequest {
                stream: r.stream as *mut Stream<'a>,
                follow: r.follow,
                first: r.first,
                rows: r.rows,
                start: r.start,
                position: r.position,
                depth: r.depth,
                early: r.early,
                lanes: r.lanes,
                ranks: r.ranks,
                plan: r.plan,
            };
            self.ask_drafts(&mut [req])
        });
        self.late = late;
        res
    }

    /// Upstream: `askDrafts` (engine.zig:459).
    pub(crate) fn ask_drafts(&mut self, requests: &mut [DraftRequest<'_, 'a>]) -> Result<(), Error> {
        let mut prepared = if self.cfg.root_copies {
            Some(crate::root_copy::prepare(self, requests)?)
        } else {
            None
        };
        let requests: &mut [DraftRequest<'_, 'a>] = match prepared.as_deref_mut() {
            Some(ready) => ready,
            None => requests,
        };
        for r in requests.iter() {
            crate::trail::event(
                self,
                &[
                    f("ev", Value::Str("draft")),
                    f("stream", Value::Str(unsafe { (*r.stream).id })),
                    f("depth", Value::Int(r.depth as i64)),
                    f("position", Value::Int(r.position as i64)),
                    f("follow", Value::U32s(r.follow)),
                    f(
                        "rows",
                        match r.rows {
                            Some(x) => Value::U32s(x),
                            None => Value::Null,
                        },
                    ),
                ],
            )?;
        }
        // A lone stream's lanes: the head tree or chain + grafts with the most
        // expected tokens a round time.
        let mut lone: Option<Box<shape::Shape>> = None;
        let asked_len;
        if self.cfg.head_trees
            && self.cfg.head_lanes > 0
            && self.alone
            && requests.len() == 1
            && requests[0].depth > 0
        {
            asked_len = 1;
            // Safety: the stream's planner state and its round counters, under
            // the crate's invariants.
            unsafe {
                let s = requests[0].stream;
                if (*s).odds.is_none() {
                    (*s).odds = Some(shape::Odds::new(shape::START_ODDS, shape::START_WEIGHT));
                }
                let draft_room = (*s).draft_room();
                let cap = 1.max(
                    shape::MAX_DEPTH
                        .min(self.cfg.head_depth as usize)
                        .min((draft_room - 1).max(1) as usize),
                );
                let odds = (*s).odds.unwrap();
                let costs = Costs {
                    window: &self.cfg.lane_costs,
                    head_ms: self.cfg.mtp_step_ms,
                    over_ms: (*s).round_over.unwrap_or(0.0),
                    tree_over_ms: (*s).tree_over,
                    measured: if self.cfg.own_prices {
                        Some(&(*s).measured)
                    } else {
                        None
                    },
                };
                let grafts = self.graft_prospect(s)?;
                // Every eighth round one size wider than the best, so the odds of
                // deeper lanes stay measured. Upstream's call (engine.zig:472):
                // the head-lane cap is cfg.head_lanes, the depth cap the
                // room-derived cap.
                let p = plan_lanes::pick(
                    &odds,
                    &costs,
                    self.cfg.head_lanes,
                    cap,
                    grafts,
                    (*s).rounds % 8 == 4,
                );
                (*s).picks[p.choice] += 1;
                (*s).graft_room = Some(p.grafts);
                if let Some(ms) = plan_lanes::table_price(&costs, &p) {
                    (*s).priced = Some((p.choice, ms));
                }
                if let Some(t) = p.tree {
                    let t = Box::new(t);
                    // A chain-shaped tree drafts and verifies as the head's chain.
                    let is_chain = t.is_chain();
                    let parents_len = t.parents.len();
                    (*s).held_levels = t.levels();
                    // The request borrows the shape only through the backend's
                    // draft below; the box outlives that call by staying in `lone`
                    // until the stream takes it.
                    let t_ptr: *const shape::Shape = &*t;
                    if is_chain {
                        requests[0].depth = parents_len as u32;
                    } else {
                        requests[0].lanes = Some(&*t_ptr);
                    }
                    lone = Some(t);
                } else {
                    requests[0].depth = p.depth;
                    requests[0].ranks = true;
                    (*s).held_levels = p.depth;
                }
            }
        } else {
            asked_len = requests.len();
            if requests.len() == 1 {
                // Safety: held_levels tracks the ask.
                unsafe {
                    (*requests[0].stream).held_levels = requests[0].depth;
                }
            }
        }
        let proposals = self.backend.proposals();
        self.backend.draft_in(&requests[..asked_len])?;
        let asked: &[DraftRequest<'_, 'a>] = &requests[..asked_len];
        for r in asked {
            // Safety: the stream's held-draft state and routed depth.
            let held_depth = if proposals {
                unsafe { (*r.stream).proposal_depth.unwrap_or(r.depth) }
            } else {
                r.depth
            };
            unsafe {
                let stream = &mut *r.stream;
                stream.drop_held();
                stream.next = Some(Held {
                    count: held_depth,
                    ..Held::default()
                });
            }
            if held_depth == 0 && proposals {
                lone = None;
            } else if let Some(l) = lone.take() {
                // Safety: the stream's lanes.
                unsafe {
                    let stream = &mut *r.stream;
                    if r.lanes.is_some() {
                        stream.next = Some(Held {
                            count: l.parents.len() as u32,
                            tokens: None,
                            parents: Some(l.parents.clone()),
                        });
                    }
                    stream.lanes = Some(l);
                }
            } else if held_depth > 0 {
                if let Some(held) = self.backend.tree(r.stream)? {
                    // Safety: the tree head's held drafts.
                    unsafe {
                        (*r.stream).next = Some(held);
                    }
                }
            }
        }
        Ok(())
    }

    /// The rows a stream's suffix matches would graft this round and the share of
    /// grafted rows it keeps (None: none). Upstream: `graftProspect`
    /// (engine.zig:504).
    fn graft_prospect(&mut self, s: *mut Stream<'a>) -> Result<Option<Grafts>, Error> {
        if self.cfg.fill_lanes == 0 {
            return Ok(None);
        }
        // Safety: the stream's graft state.
        let (rounds, graft_hit, recall_hit) = unsafe {
            let st = &*s;
            (st.rounds, st.graft_hit, st.recall_hit)
        };
        let probe_round = rounds % 8 == 0;
        let room = self.cfg.fill_lanes.saturating_sub(1) as usize;
        let found = windows::candidates(self, s, room, probe_round);
        if found.is_empty() {
            return Ok(None);
        }
        let b = fill::graft(fill::Trunk::default(), &found, room);
        // Each source's recent share of grafted rows kept; every eighth round
        // at least the floor, so grafts get retried.
        let own_hit = if probe_round {
            graft_hit.max(self.cfg.fill_floor)
        } else {
            graft_hit
        };
        let recall_hit = if probe_round {
            recall_hit.max(self.cfg.fill_floor)
        } else {
            recall_hit
        };
        let mut recalled: f64 = 0.0;
        for &x in &b.recalled {
            recalled += f64::from(u8::from(x));
        }
        let rows = b.tokens.len() as f64;
        let hit = if recalled == 0.0 {
            own_hit
        } else {
            (own_hit * (rows - recalled) + recall_hit * recalled) / rows
        };
        Ok(Some(Grafts {
            rows: b.tokens.len() as u32,
            hit,
        }))
    }

    /// One token, the next forward queued first; a copied continuation ahead
    /// switches to verify windows. Upstream: `pipelinedRound` (engine.zig:519).
    fn pipelined_round(&mut self, s: *mut Stream<'a>) -> Result<Result_, Error> {
        // Safety: the stream's pipe state, phase by phase.
        let before = unsafe { (*s).mode };
        // an adopted stream holds neither a mode nor a queued step: it starts
        // where a drain step leaves one (engine.zig:450)
        let mode = unsafe {
            (*s).mode.unwrap_or(if (*s).inflight.is_none() {
                Mode::Verify
            } else {
                Mode::Pipe
            })
        };
        let mut result = Result_ { rows: 1, keep: 1 };
        if mode == Mode::Verify || mode == Mode::Exit {
            // Safety: a copy proposal ahead.
            let proposal = if mode == Mode::Verify && self.cfg.family_width >= 2 {
                windows::copy_proposal(self, s)?
            } else {
                windows::Copy::default()
            };
            if !proposal.tokens.is_empty() {
                let got = self.family_round(s, Some(proposal))?;
                // Safety: the mode switch.
                unsafe {
                    let x = &mut *s;
                    if got.keep == 1 || !x.force.is_empty() {
                        x.mode = Some(Mode::Exit);
                    }
                }
            } else {
                // Nothing to copy: back to steps queued ahead (this one lands next
                // round).
                unsafe {
                    let pending = (*s).pending.expect("a piped stream holds a pending token");
                    (*s).mode = Some(Mode::Pipe);
                    self.queue_next(s, Feed::Value(pending))?;
                }
            }
            crate::trail::pipe(self, s, before, &[])?;
            return Ok(result);
        }
        let mut current = Feed::Handle(unsafe { (*s).inflight }.expect("a piped stream holds a queued draw"));
        unsafe { (*s).inflight = None };
        if let Some(t) = self.forced_next(s)? {
            current = Feed::Value(t);
        }
        let token: u32;
        if mode == Mode::Drain {
            // The last queued step: no new one.
            token = self.read_feed(current)?;
            unsafe { (*s).mode = Some(Mode::Verify) };
        } else {
            // The GPU starts the next step first.
            self.queue_next(s, current)?;
            token = self.read_feed(current)?;
        }
        // Safety: the commit.
        unsafe {
            (*s).rounds += 1;
        }
        let landed = unsafe { (*s).commit(&[token], &[])? };
        unsafe { (*s).pending = Some(token) };
        if self.cfg.root_copies {
            // Safety: the stream pointer.
            unsafe {
                (*s).root_copy_miss = false;
            }
        }
        // Safety: the stream's Recall reader, its step's own rounds set the bar.
        unsafe {
            if let Some(r) = (*s).recall.as_mut() {
                let r: &mut crate::recall::Reader = &mut **r;
                r.note_head(1);
            }
        }
        unsafe {
            let x = &mut *s;
            if self.cfg.family_width >= 2
                && x.mode.unwrap_or(Mode::Pipe) == Mode::Pipe
                && !x.finished
                && x.drafts
            {
                let ahead = windows::copy_proposal(self, s)?;
                if !ahead.tokens.is_empty() {
                    // A copy window is ahead: land the queued step.
                    x.mode = Some(Mode::Drain);
                }
            }
        }
        // Safety: the landed tail.
        let got: &'static [u32] = unsafe {
            let emitted = (*s).emitted();
            self.arena()
                .alloc_slice_copy(&emitted[emitted.len() - landed..])
        };
        crate::trail::pipe(self, s, before, got)?;
        result.keep = 1;
        Ok(result)
    }

    /// Land the queued token without queuing another (a shared round is
    /// synchronous). Upstream: `landInflight` (engine.zig:558).
    pub(crate) fn land_inflight(&mut self, s: *mut Stream<'a>) -> Result<(), Error> {
        let mut current = Feed::Handle(unsafe { (*s).inflight }.expect("the stream holds a queued draw"));
        unsafe { (*s).inflight = None };
        if let Some(t) = self.forced_next(s)? {
            current = Feed::Value(t);
        }
        let token = self.read_feed(current)?;
        unsafe {
            (*s).rounds += 1;
        }
        let landed = unsafe { (*s).commit(&[token], &[])? };
        unsafe { (*s).pending = Some(token) };
        unsafe { (*s).mode = Some(Mode::Verify) };
        // Safety: the landed tail, for the trail.
        let got: &'static [u32] = unsafe {
            let emitted = (*s).emitted();
            self.arena()
                .alloc_slice_copy(&emitted[emitted.len() - landed..])
        };
        crate::trail::event(
            self,
            &[
                f("ev", Value::Str("land")),
                f("stream", Value::Str(unsafe { (*s).id })),
                f("got", Value::U32s(got)),
            ],
        )?;
        Ok(())
    }

    /// Feed a token and queue the draw of the next at the new cache length.
    /// Upstream: `queueNext` (engine.zig:571).
    fn queue_next(&mut self, s: *mut Stream<'a>, feed: Feed) -> Result<(), Error> {
        unsafe {
            (*s).cache_len += 1;
            let position = (*s).cache_len;
            let h = self.backend.queue(s, feed, position)?;
            (*s).inflight = Some(h);
            if let Some(log) = &mut self.log {
                let i = log.add(&[
                    f("ev", Value::Str("queue")),
                    f("stream", Value::Str((*s).id)),
                    f("position", Value::Int(position as i64)),
                    f("token", Value::Null),
                ]);
                self.unread.push(Unread { event: i, handle: h });
            }
        }
        Ok(())
    }

    /// The thinking budget's or a forced fix's token at the next position instead
    /// of the draw. Upstream: `forcedNext` (engine.zig:582).
    pub(crate) fn forced_next(&mut self, s: *mut Stream<'a>) -> Result<Option<u32>, Error> {
        // Safety: the stream's own queues.
        unsafe {
            if let Some(t) = (*s).pop_force() {
                return Ok(Some(t));
            }
            if (*s).cuts_next() {
                return Ok(Some((*s).start_close()));
            }
        }
        Ok(None)
    }

    /// Upstream: `readFeed`.
    pub(crate) fn read_feed(&mut self, feed: Feed) -> Result<u32, Error> {
        match feed {
            Feed::Handle(h) => self.backend.read(h),
            Feed::Value(v) => Ok(v),
        }
    }

    pub(crate) unsafe fn release_for_sweep(&mut self, s: *mut Stream<'a>) {
        // Safety: the caller holds the live stream invariants.
        self.release(s);
    }

    pub(crate) fn release(&mut self, s: *mut Stream<'a>) {
        self.preempt.drop_stream(self.backend, s);
        self.late.cancel(unsafe { &*s });
        if self.cfg.copy_guard {
            crate::lone_copy::keep(self, unsafe { &*s });
        }
        if self.cfg.lone_cost_tile > 0 {
            // Safety: the stream is live until this release drops its state.
            let sref = unsafe { &*s };
            let slot = lone_costs::slot(&mut self.lone_kept, sref);
            lone_costs::keep(slot, sref);
        }
        // Safety: the stream's round state.
        unsafe {
            if let Some(h) = (*s).inflight.take() {
                let _ = self.backend.read(h); // frees the backend's ring slot
            }
            (*s).drop_round_state();
        }
        self.backend.release(s);
    }

    /// `windows::plan` without the middle-man borrow: the engine method callers
    /// upstream reach through `win.plan(e, s, copied)`.
    pub(crate) fn plan_one(
        &mut self,
        s: *mut Stream<'a>,
        copied: Option<windows::Copy>,
    ) -> Result<Plan<'a>, Error> {
        windows::plan(self, s, copied)
    }
}


impl Drop for Engine<'_> {
    fn drop(&mut self) {
        // Free any preemption swaps still owned by a paused lane; the streams'
        // own flags live with their owners (upstream `deinit`).
        self.preempt.drain(self.backend);
        self.grammar_workers.deinit();
    }
}
