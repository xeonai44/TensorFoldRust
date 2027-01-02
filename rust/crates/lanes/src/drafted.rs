//! A target backend with an external drafter in front; dropping releases no
//! stream, so callers release first.
//!
//! Port of `zig/src/core/lanes/drafted.zig` (541 lines). Upstream's
//! function-pointer vtable is the [`Backend`] trait here, so `Drafted`
//! implements it directly (the 32 comptime vtable shapes are runtime checks)
//! and the wrapper owns its target and drafter as trait objects. The
//! per-stream lanes are a `HashMap` over the raw stream pointers, as upstream
//! keys them. The stepped prompt pass (`prefill_step`, absorbed chunk by
//! chunk, and the lazy `prompt_held` wait) is ported; the proposal routing and
//! the Mock walk remain deferred because they read fields the port has not
//! reached. Upstream's `s.fed` replay frontier has no Rust stream field, so the
//! stepped pass reads `fill_at` only.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use crate::Error;
use crate::backend::{Alternative, Backend, DraftRequest, Features, Feed, Verified, Window};
use crate::config::Model;
use crate::drafter::{Absorb, Drafter, Hold, OWED_MAX};
use crate::stream::{Held, Stream};
use tensorfold_engine::LogprobRow;

/// What the wrapper knows of a drafting stream.
///
/// Upstream: `drafted.zig:11  const Lane`.
#[derive(Clone, Copy)]
struct Lane {
    /// The drafter has absorbed the row before the next draft (it can draft).
    rows: bool,
    /// Drafts the next verify takes as fillers instead (a prompt restored
    /// whole: no row to draft from).
    filler: u32,
    /// The first token of the grown tree read back this round, until a verify
    /// carries it.
    tree_first: Option<u32>,
    /// The grown tree's nodes the last verify carried, told to the drafter
    /// with its kept rows.
    offered: u32,
    /// A prompt pass going a step at a time: the prompt rows the drafter has
    /// been given.
    stepped: Option<u64>,
    /// The first kept row the drafter has not absorbed (`owed_n` of them,
    /// depth-0 rounds').
    owed_from: u64,
    owed_n: u32,
    /// The token after each owed row, as its round gave it.
    owed_follow: [u32; OWED_MAX],
    /// A lazy drafter's prompt chunks from here wait in the target, absorbed
    /// at the last.
    prompt_from: Option<u64>,
    /// True when prefill `take()` already absorbed `prompt_len - 1`.
    warmed_last: bool,
}

impl Default for Lane {
    fn default() -> Lane {
        Lane {
            rows: false,
            filler: 0,
            tree_first: None,
            offered: 0,
            stepped: None,
            owed_from: 0,
            owed_n: 0,
            owed_follow: [0; OWED_MAX],
            prompt_from: None,
            warmed_last: false,
        }
    }
}

/// One absorb queued for the round's single absorb call (upstream appends
/// `dr.Absorb` entries to `x.absorbs` and calls `absorb` once).
struct QueuedAbsorb<'s> {
    stream: *mut Stream<'s>,
    features: Features,
    start: u64,
    follow: Vec<u32>,
    rows: Option<Vec<u32>>,
    prompt: bool,
    propose: bool,
    offered: u32,
}

/// The drafting wrapper.
///
/// Upstream: `drafted.zig:24  pub const Drafted`. The lanes are keyed by the
/// stream's address (the lifetime erased, as upstream's pointers carry none),
/// and a round's scratch is local: only the last verify's stream addresses
/// are kept, for `keep`'s position check.
pub struct Drafted<'a> {
    pub target: Box<dyn Backend + 'a>,
    pub drafter: Box<dyn Drafter + 'a>,
    /// Streams the drafter has opened, by address.
    lanes: HashMap<usize, Lane>,
    /// The streams of the last verify, in window order.
    last_streams: Vec<usize>,
    /// The target reads held drafts from the drafter itself (`Window::held`),
    /// so windows without fillers pass as they are.
    pub held_on_target: bool,
    pub first_rows: bool,
    /// The pending token of each request that absorbs its row without a
    /// follow list: a stable buffer so the queued absorb may borrow it
    /// (drafted.zig's pointer into the request's own tokens).
    pending_follow: Vec<u32>,
}

impl<'a> Drafted<'a> {
    /// The wrapper, with the target told the drafter's taps before any
    /// forward.
    ///
    /// Upstream: `drafted.zig:42  pub fn init`.
    ///
    /// # Errors
    /// The target's feature-preparation refusal.
    pub fn init(
        mut target: Box<dyn Backend + 'a>,
        drafter: Box<dyn Drafter + 'a>,
    ) -> Result<Drafted<'a>, Error> {
        target.prepare_features(drafter.taps())?;
        Ok(Drafted {
            target,
            drafter,
            lanes: HashMap::new(),
            last_streams: Vec::new(),
            held_on_target: false,
            first_rows: false,
            pending_follow: Vec::new(),
        })
    }

    /// The target's facts shaped by this drafter's
    /// (drafted.zig:99 facts).
    pub fn facts<'t>(&'t self, target: Model<'t>) -> Model<'t> {
        let d = self.drafter.facts();
        let mut m = target;
        m.mtp = true;
        m.draft_kv = d.draft_kv;
        m.speculate = true;
        m.speculate_early = false;
        m.allocate_shared_drafts = true;
        m.drafts = d.depth.min(target.exact_width.saturating_sub(1));
        m.mtp_step_ms = d.step_ms;
        m.fixed_draft_block = d.fixed_block;
        m.draft_prior = d.prior;
        m.plain_guard = d.plain_guard;
        m.draft_streams = d.batched;
        m.shared_heads = target.shared_heads && d.shared_heads;
        m.draft_probabilities = false;
        m.head_trees = d.trees;
        m.copy_first = d.copy_first;
        m.hold_costs = d.hold_costs;
        m.absorb_ms = if d.lazy_rows > 0 { d.absorb_ms } else { 0.0 };
        if d.chances && self.drafter.has_chances() {
            // a chain's drafts priced by the drafter's own chances; the next
            // hold as deep as the grant and its slack
            m.draft_probabilities = d.confidence_floor.is_none();
            m.draft_confidence = d.confidence_floor;
            m.granted_depth = d.confidence_floor.is_none();
            m.draft_slack = d.slack;
        }
        if d.tree_nodes > 0 {
            // the drafter grows its own trees, best first, and prices their
            // nodes
            m.drafts = d.tree_nodes.min(target.exact_width.saturating_sub(1));
            if d.shared_cap > 0 {
                m.shared_mtp_cap = if m.shared_mtp_cap > 0 {
                    m.shared_mtp_cap.min(d.shared_cap)
                } else {
                    d.shared_cap
                };
            }
            m.draft_probabilities = self.drafter.has_chances();
            m.head_trees = false;
        }
        m.limit_shared_drafts = (target.limit_shared_drafts || d.limit_shared_drafts)
            && !m.draft_probabilities
            && m.draft_confidence.is_none();
        if d.copy_match > 0 {
            m.copy_match = d.copy_match;
        }
        if !d.window_costs.is_empty() {
            m.window_costs = d.window_costs;
        }
        if !d.lane_costs.is_empty() {
            m.lane_costs = d.lane_costs;
        }
        m
    }

    /// Device bytes an admitted stream takes: the target's own and the
    /// drafter's for the same stream (drafted.zig:142).
    ///
    /// # Errors
    /// [`Error::StreamSizeOverflow`] for an overflowing sum.
    pub fn stream_bytes(&self, target: usize) -> Result<usize, Error> {
        target
            .checked_add(self.drafter.facts().stream_bytes)
            .ok_or(Error::StreamSizeOverflow)
    }

    /// The proposal mode the drafter is in: a non-legacy service whose
    /// planned hold and clear entries both stand (drafted.zig:60 `planned`).
    fn planned(&self) -> bool {
        match self.drafter.proposal_head() {
            Some(service) => {
                service.mode != crate::proposal_head::Mode::Legacy
                    && self.drafter.has_hold_planned()
                    && self.drafter.has_clear_proposals()
            }
            None => false,
        }
    }

    /// Clear a stream's proposals before a routed request: the wrapper's
    /// filler/tree state and the drafter's own (drafted.zig:147
    /// `clearProposals`).
    fn clear_proposals_inner(&mut self, s: *mut Stream<'_>) {
        if let Some(lane) = self.lanes.get_mut(&(s as usize)) {
            lane.filler = 0;
            lane.tree_first = None;
        }
        self.drafter.clear_proposals(s);
    }

    /// A reply of one token is the first token alone: no draft reads its
    /// prompt, so nothing is absorbed.
    ///
    /// Upstream: `drafted.zig:160  fn drafting`.
    fn drafting(s: &Stream<'_>) -> bool {
        s.max_new > 1
    }

    /// Where the target's prompt pass started: the restore, or below it where
    /// the pass re-ran the kept rows.
    ///
    /// Upstream: `drafted.zig:165  fn passFrom`.
    fn pass_from(s: &Stream<'_>) -> u32 {
        s.rebuilt.unwrap_or(s.cached)
    }

    /// A fresh_only drafter's slot holds no restored row: unless the pass
    /// re-ran its reach, holds are fillers.
    ///
    /// Upstream: `drafted.zig:170  fn restored`.
    fn restored(&self, s: &Stream<'_>) -> bool {
        let from = Drafted::pass_from(s);
        if !self.drafter.fresh_only() || from == 0 {
            return false;
        }
        let reach = self.drafter.facts().prompt_reach; // 0: unbounded
        reach == 0
            || u64::from(from)
                > (s.prompt().len() as u64)
                    .saturating_sub(1)
                    .saturating_sub(u64::from(reach))
    }

    /// Drop a stream: release the drafter's lane and the target's stream.
    ///
    /// Upstream: `drafted.zig:465  fn dropStream`.
    fn drop_stream(&mut self, s: *mut Stream<'_>) {
        if self.lanes.remove(&(s as usize)).is_some() {
            self.drafter.release(s);
        }
        self.target.release(s);
    }

    /// Prompt rows `[kept, to)` the drafter's reach reads, cut to it.
    ///
    /// Upstream: `drafted.zig:200  fn absorbPrompt`.
    ///
    /// # Errors
    /// The target's feature-read refusal or the drafter's absorb refusal.
    fn absorb_prompt(&mut self, s: *mut Stream<'_>, kept: u64, to: u64) -> Result<(), Error> {
        let reach = self.drafter.facts().prompt_reach;
        // Safety: the caller passes a live stream.
        let prompt_len = unsafe { (*s).prompt().len() } as u64;
        let from = if reach > 0 {
            kept.max((prompt_len - 1).saturating_sub(u64::from(reach)))
        } else {
            kept
        };
        if to > from {
            let f = self
                .target
                .features(s, self.drafter.taps(), from, (to - from) as u32)?;
            self.take(s, f, from)
        } else {
            Ok(())
        }
    }

    /// A lazy drafter's earlier chunk rows wait for the last chunk's where the
    /// target holds them (`prompt_held`).
    ///
    /// Upstream: `drafted.zig:233  fn waits`.
    fn waits(&mut self, s: *mut Stream<'_>, from: u64) -> bool {
        let d = self.drafter.facts();
        if d.lazy_rows == 0 {
            return false;
        }
        // Safety: the caller passes a live stream.
        let Some(kept) = self.target.prompt_held(s) else {
            return false;
        };
        // Safety: the caller passes a live stream.
        let len = unsafe { (*s).prompt().len() } as u64;
        d.prompt_reach > 0
            && kept
                <= from.max(
                    len.saturating_sub(1)
                        .saturating_sub(u64::from(d.prompt_reach)),
                )
    }

    /// One step of the target's prompt pass, then the drafter absorbs the
    /// chunk's rows (as `take`); it opens the stream at the first step.
    ///
    /// Upstream: `drafted.zig:208  fn prefillStep`.
    ///
    /// # Errors
    /// The target's, drafter's or feature-read refusal; a failed step drops both
    /// lanes as upstream's `errdefer dropStream` does.
    fn prefill_step_inner(
        &mut self,
        s: *mut Stream<'_>,
        max_rows: u32,
    ) -> Result<Option<bool>, Error> {
        // Safety: the caller passes a live stream.
        if !unsafe { &*s }.drafts {
            return self.target.prefill_step(s, max_rows);
        }
        let done = match self.target.prefill_step(s, max_rows) {
            Ok(Some(more)) => !more,
            Ok(None) => return Ok(None),
            Err(e) => {
                self.drop_stream(s);
                return Err(e);
            }
        };
        let key = s as usize;
        if !self.lanes.contains_key(&key) {
            // the target's lane is open now: the drafter that keeps its
            // stream's rows finds it
            if let Err(e) = self.drafter.open(s) {
                self.drop_stream(s);
                return Err(e);
            }
            self.lanes.insert(key, Lane::default());
        }
        // Safety: the caller passes a live stream.
        let s_ref = unsafe { &*s };
        let lane = self.lanes.get(&key).expect("the lane was just inserted");
        let from = lane
            .stepped
            .unwrap_or_else(|| u64::from(Drafted::pass_from(s_ref)));
        let to: u64 = if done {
            s_ref.prompt().len() as u64
        } else {
            u64::from(s_ref.fill_at.load(Ordering::Relaxed))
        };
        if let Some(lane) = self.lanes.get_mut(&key) {
            lane.stepped = if done { None } else { Some(to) };
        }
        if !Drafted::drafting(s_ref) || self.restored(s_ref) {
            return Ok(Some(!done));
        }
        let waits = to > from && !done && self.waits(s, from);
        if waits {
            if let Some(lane) = self.lanes.get_mut(&key) {
                if lane.prompt_from.is_none() {
                    // absorbed with the last chunk's rows
                    lane.prompt_from = Some(from);
                }
            }
        } else if to > from {
            let kept = self
                .lanes
                .get(&key)
                .and_then(|lane| lane.prompt_from)
                .unwrap_or(from);
            if let Some(lane) = self.lanes.get_mut(&key) {
                lane.prompt_from = None;
            }
            if let Err(e) = self.absorb_prompt(s, kept, to) {
                self.drop_stream(s);
                return Err(e);
            }
        }
        Ok(Some(!done))
    }

    /// Absorb one feature view's rows, keeping the follow tokens the stream's
    /// prompt gives.
    ///
    /// Upstream: `drafted.zig:243  fn take`.
    ///
    /// # Errors
    /// The drafter's absorb refusal.
    fn take(&mut self, s: *mut Stream<'_>, f: Features, start: u64) -> Result<(), Error> {
        Drafted::take_rows(self.drafter.as_mut(), &mut self.lanes, s, f, start)
    }

    /// `take` over split drafter and lane state, so the `prefill_features`
    /// sink can hold both while the target is borrowed mutably.
    fn take_rows(
        drafter: &mut dyn Drafter,
        lanes: &mut HashMap<usize, Lane>,
        s: *mut Stream<'_>,
        f: Features,
        start: u64,
    ) -> Result<(), Error> {
        // Safety: the caller passes a live stream.
        let s_ref = unsafe { &mut *s };
        let ids_len = s_ref.prompt().len();
        let warm_last = drafter.facts().prefill_warm_last_row;
        let limit: u64 = if warm_last {
            ids_len as u64
        } else {
            ids_len as u64 - 1
        };
        if start >= limit || !Drafted::drafting(s_ref) {
            return Ok(());
        }
        let mut rows = f;
        rows.rows = (rows.rows as u64).min(limit - start) as u32;
        let follow_start = ((start + 1) as usize).min(ids_len);
        let follow_len = (rows.rows as usize).min(ids_len - follow_start);
        let ids = s_ref.prompt();
        drafter.absorb(&[Absorb {
            stream: s,
            features: rows,
            start,
            follow: &ids[follow_start..follow_start + follow_len],
            rows: None,
            prompt: true,
            propose: true,
            offered: 0,
        }])?;
        if warm_last && start + u64::from(rows.rows) == ids_len as u64 {
            if let Some(lane) = lanes.get_mut(&(s as usize)) {
                lane.warmed_last = true;
                lane.rows = true;
            }
        }
        Ok(())
    }

    /// One absorb for every request's kept rows, then one hold for every
    /// request that wants drafts and can draft.
    ///
    /// Upstream: `drafted.zig:344  fn draft`.
    ///
    /// # Errors
    /// [`Error::TreesNotBuilt`] for a tree request without tree support,
    /// [`Error::NotDrafting`] for a stream the drafter has not opened, and
    /// the target's and drafter's own refusals.
    fn draft_requests<'s>(&mut self, requests: &[DraftRequest<'_, 's>]) -> Result<(), Error> {
        let mut absorbs: Vec<QueuedAbsorb<'s>> = Vec::new();
        let mut holds: Vec<Hold<'_, '_>> = Vec::new();
        let mut firsts = vec![0u32; requests.len()];
        self.pending_follow.clear();
        self.pending_follow.resize(requests.len(), 0);
        let mut deferred: Vec<(usize, *mut Stream<'s>, Features, u64, bool)> = Vec::new();
        let (trees, lazy) = {
            let facts = self.drafter.facts();
            (facts.trees, facts.lazy_rows.min(OWED_MAX as u32))
        };
        let mut warmed_first = false;
        for (i, r) in requests.iter().enumerate() {
            if r.lanes.is_some() && !trees {
                return Err(Error::TreesNotBuilt);
            }
            let stream = r.stream;
            if !self.lanes.contains_key(&(stream as usize)) {
                return Err(Error::NotDrafting);
            }
            self.lanes.get_mut(&(stream as usize)).unwrap().filler = 0;
            // a new request supersedes fillers a copy round left unused
            if self.restored(unsafe { &*stream }) {
                // no absorb or hold: fillers until a rebuilt state; the first
                // token still read
                let tok = if r.rows.is_none() {
                    self.first_token(r)?
                } else {
                    0
                };
                self.lanes.get_mut(&(stream as usize)).unwrap().filler = r.depth;
                if r.rows.is_none() {
                    firsts[i] = tok;
                }
                continue;
            }
            let pending: u32;
            match r.rows {
                Some(rows) => {
                    let mut prefix = true;
                    for (j, row) in rows.iter().enumerate() {
                        prefix = prefix && *row as usize == j;
                    }
                    let lane = *self.lanes.get(&(stream as usize)).unwrap();
                    let next = lane.owed_from + u64::from(lane.owed_n) == r.start;
                    let defer = prefix
                        && r.depth == 0
                        && lane.offered == 0
                        && lane.owed_n + rows.len() as u32 <= lazy
                        && (lane.owed_n == 0 || next);
                    if lane.owed_n > 0 && !defer {
                        self.pay_debt(stream, next, &mut absorbs)?;
                    }
                    if defer {
                        let lane = self.lanes.get_mut(&(stream as usize)).unwrap();
                        if lane.owed_n == 0 {
                            lane.owed_from = r.start;
                        }
                        let at = lane.owed_n as usize;
                        lane.owed_follow[at..at + rows.len()]
                            .copy_from_slice(&r.follow[..rows.len()]);
                        lane.owed_n += rows.len() as u32;
                        lane.rows = true;
                        continue;
                    }
                    let n: u32 = if prefix {
                        rows.len() as u32
                    } else {
                        rows[rows.len() - 1] + 1
                    };
                    let taps = self.drafter.taps();
                    let f = self.target.features(stream, taps, r.start, n)?;
                    let offered = self.lanes.get_mut(&(stream as usize)).unwrap().offered;
                    self.lanes.get_mut(&(stream as usize)).unwrap().offered = 0;
                    absorbs.push(QueuedAbsorb {
                        stream,
                        features: f,
                        start: r.start,
                        follow: r.follow[..rows.len()].to_vec(),
                        rows: if prefix { None } else { Some(rows.to_vec()) },
                        prompt: false,
                        propose: r.depth > 0,
                        offered,
                    });
                    pending = r.follow[rows.len() - 1];
                    self.lanes.get_mut(&(stream as usize)).unwrap().rows = true;
                }
                None => {
                    let lane = *self.lanes.get(&(stream as usize)).unwrap();
                    if lane.owed_n > 0 {
                        self.pay_debt(stream, true, &mut absorbs)?;
                    }
                    let tok = self.first_token(r)?;
                    firsts[i] = tok;
                    pending = tok;
                    // Safety: the caller passes a live stream.
                    let last = unsafe { (*stream).prompt_len as u64 - 1 };
                    if lane.warmed_last {
                        self.lanes.get_mut(&(stream as usize)).unwrap().warmed_last = false;
                        self.lanes.get_mut(&(stream as usize)).unwrap().rows = true;
                        warmed_first = true;
                    } else if u64::from(unsafe { (*stream).cached }) <= last
                        && r.depth == 0
                        && lazy > 0
                    {
                        let lane = self.lanes.get_mut(&(stream as usize)).unwrap();
                        lane.owed_from = last;
                        lane.owed_follow[0] = tok;
                        lane.owed_n = 1;
                        lane.rows = true;
                    } else if u64::from(unsafe { (*stream).cached }) <= last {
                        let taps = self.drafter.taps();
                        let f = self.target.features(stream, taps, last, 1)?;
                        // the follow slice is made after the loop, from a
                        // stable buffer
                        self.pending_follow[i] = tok;
                        deferred.push((i, stream, f, last, r.depth > 0));
                        self.lanes.get_mut(&(stream as usize)).unwrap().rows = true;
                    }
                }
            }
            if r.depth == 0 {
                continue;
            }
            let lane = *self.lanes.get(&(stream as usize)).unwrap();
            if !lane.rows {
                // nothing to draft from yet: fillers this round, the drafter
                // from the next
                self.lanes.get_mut(&(stream as usize)).unwrap().filler = r.depth;
                continue;
            }
            // Safety: the caller passes a live stream.
            let s_ref = unsafe { &*stream };
            holds.push(Hold {
                stream,
                pending,
                position: r.position,
                depth: r.depth,
                plan: r.plan,
                lanes: r.lanes.map(|x| x as *const _),
                tokens: &s_ref.context,
                // The stream carries the engine's re-exported sampling record;
                // Drafter::Hold carries the crate-local one (same fields).
                sampling: unsafe { (*stream).sampling }.map(|s| crate::sampling::Sampling {
                    seed: s.seed,
                    temperature: s.temperature,
                    top_k: s.top_k,
                    top_p: s.top_p,
                    min_p: s.min_p,
                }),
            });
        }
        if warmed_first && absorbs.is_empty() && deferred.is_empty() && !holds.is_empty() {
            return self.drafter.hold(&holds);
        }
        for (i, stream, features, start, propose) in deferred {
            absorbs.push(QueuedAbsorb {
                stream,
                features,
                start,
                follow: self.pending_follow[i..][..1].to_vec(),
                rows: None,
                // upstream's deferred last-prompt-row literal keeps Absorb's
                // default `prompt = true` (drafted.zig:398)
                prompt: true,
                propose,
                offered: 0,
            });
        }
        let ready: Vec<Absorb<'_, '_>> = absorbs
            .iter()
            .map(|a| Absorb {
                stream: a.stream,
                features: a.features,
                start: a.start,
                follow: &a.follow,
                rows: a.rows.as_deref(),
                prompt: a.prompt,
                propose: a.propose,
                offered: a.offered,
            })
            .collect();
        // Upstream: `drafted.zig:411` hands the round to the drafter's fused
        // entry when it has one and no proposal service routes it.
        let legacy = match self.drafter.proposal_head() {
            None => true,
            Some(service) => service.mode == crate::proposal_head::Mode::Legacy,
        };
        if self.drafter.has_draft_round() && legacy && (!ready.is_empty() || !holds.is_empty()) {
            return self.drafter.draft_round(&ready, &holds);
        }
        if !ready.is_empty() {
            self.drafter.absorb(&ready)?;
        }
        if !holds.is_empty() {
            self.drafter.hold(&holds)?;
        }
        Ok(())
    }

    /// A request's prompt-last token: read back from the target, or the value
    /// it was given.
    ///
    /// Upstream: `drafted.zig:423  fn firstToken`.
    fn first_token(&mut self, r: &DraftRequest<'_, '_>) -> Result<u32, Error> {
        let Some(feed) = r.first else {
            return Err(Error::NoFirstToken);
        };
        match feed {
            Feed::Handle(h) => self.target.read(h),
            Feed::Value(v) => Ok(v),
        }
    }

    /// The owed rows, oldest first, ahead of this round's: one view of the
    /// target's features (at most `OWED_MAX` rows).
    ///
    /// Upstream: `drafted.zig:432  fn payDebt`.
    fn pay_debt<'s>(
        &mut self,
        s: *mut Stream<'s>,
        contiguous: bool,
        absorbs: &mut Vec<QueuedAbsorb<'s>>,
    ) -> Result<(), Error> {
        if !contiguous {
            return Err(Error::OwedRowsNotContiguous);
        }
        let lane = *self.lanes.get(&(s as usize)).unwrap();
        let taps = self.drafter.taps();
        let f = self.target.features(s, taps, lane.owed_from, lane.owed_n)?;
        absorbs.push(QueuedAbsorb {
            stream: s,
            features: f,
            start: lane.owed_from,
            follow: lane.owed_follow[..lane.owed_n as usize].to_vec(),
            rows: None,
            prompt: false,
            propose: true,
            offered: 0,
        });
        self.lanes.get_mut(&(s as usize)).unwrap().owed_n = 0;
        Ok(())
    }

    /// A stream another driver decoded on the drafter's own state (a lone
    /// driver): the next draft absorbs and holds.
    ///
    /// Upstream: `drafted.zig:457  pub fn adopt`.
    ///
    /// # Errors
    /// The drafter's open refusal.
    pub fn adopt(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        if !self.lanes.contains_key(&(s as usize)) {
            self.drafter.open(s)?;
        }
        self.lanes.insert(
            s as usize,
            Lane {
                rows: true,
                ..Lane::default()
            },
        );
        Ok(())
    }

    /// A test's view of a stream's wrapper lane (upstream tests read
    /// `x.lanes.getPtr(s)` directly).
    #[doc(hidden)]
    #[must_use]
    pub fn lane_for_test(&self, s: *const Stream<'_>) -> Option<DraftedLaneTest> {
        self.lanes.get(&(s as usize)).map(|l| DraftedLaneTest {
            rows: l.rows,
            filler: l.filler,
            tree_first: l.tree_first,
            offered: l.offered,
            stepped: l.stepped,
        })
    }

    /// A test's replacement of a stream's wrapper lane fields (upstream
    /// tests assign `.{}` into `x.lanes.getPtr(s)`).
    #[doc(hidden)]
    pub fn set_lane_for_test(&mut self, s: *const Stream<'_>, v: DraftedLaneTest) -> bool {
        let Some(lane) = self.lanes.get_mut(&(s as usize)) else {
            return false;
        };
        lane.rows = v.rows;
        lane.filler = v.filler;
        lane.tree_first = v.tree_first;
        lane.offered = v.offered;
        lane.stepped = v.stepped;
        true
    }
}

/// The wrapper lane fields upstream tests read and write directly.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftedLaneTest {
    pub rows: bool,
    pub filler: u32,
    pub tree_first: Option<u32>,
    pub offered: u32,
    pub stepped: Option<u64>,
}

impl<'a> Backend for Drafted<'a> {
    /// The target's prompt pass, then the drafter absorbs its rows but the
    /// last.
    ///
    /// Upstream: `drafted.zig:178  fn prefill`.
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        // Safety: the caller passes a live stream.
        if unsafe { (*s).drafts } && self.target.has_prefill_features() {
            // chunk by chunk: no whole prompt's taps held (drafted.zig:180)
            self.drafter.open(s)?;
            self.lanes.insert(s as usize, Lane::default());
            let taps = self.drafter.taps().to_vec();
            let result = {
                let Drafted {
                    target,
                    drafter,
                    lanes,
                    ..
                } = self;
                let mut take = |s: *mut Stream<'_>, f: Features, start: u64| {
                    Drafted::take_rows(drafter.as_mut(), lanes, s, f, start)
                };
                let sink = crate::backend::FeatureSink::new(&mut take);
                target.prefill_features(s, &taps, sink)
            };
            if result.is_err() {
                self.drop_stream(s);
            }
            return result;
        }
        self.target.prefill(s)?;
        // Safety: the caller passes a live stream.
        let s_ref = unsafe { &*s };
        if !s_ref.drafts {
            return Ok(());
        }
        // before open: a stream opened is always one the wrapper releases
        self.drafter.open(s)?;
        self.lanes.insert(s as usize, Lane::default());
        let ids_len = s_ref.prompt().len();
        let from = Drafted::pass_from(s_ref) as usize;
        if ids_len < from + 2 || !Drafted::drafting(s_ref) || self.restored(s_ref) {
            return Ok(());
        }
        self.absorb_prompt(s, from as u64, ids_len as u64 - 1)
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.target.first(s, position)
    }

    fn first_before_draft(&self) -> bool {
        self.target.first_before_draft() || self.drafter.lazy()
    }

    fn keep_full_lone(&self) -> bool {
        self.target.keep_full_lone()
    }

    fn penalties(&self) -> bool {
        self.target.penalties()
    }

    fn warm_images(&self) -> bool {
        self.target.warm_images()
    }

    fn chunk_invariant(&self) -> bool {
        self.target.chunk_invariant()
    }

    fn has_cancel_prefill(&self) -> bool {
        self.target.has_cancel_prefill()
    }

    fn has_first_row(&self) -> bool {
        self.first_rows
    }

    fn has_first_masked(&self) -> bool {
        self.target.has_first_masked()
    }

    fn has_held(&self) -> bool {
        true
    }

    fn has_probabilities(&self) -> bool {
        true
    }

    fn has_tree(&self) -> bool {
        true
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        if !self.target.has_first_masked() {
            return Err(Error::Backend("StructuresUnsupported".into()));
        }
        self.target.first_masked(s, position, mask)
    }

    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<LogprobRow, Error> {
        self.target.first_row(s)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.target.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.target.read(handle)
    }

    /// The drafts a stream holds: a filler round fills with its pending
    /// token, else the drafter's held drafts (drafted.zig:325).
    ///
    /// # Errors
    /// [`Error::NotDrafting`] for an unopened stream, [`Error::NoFirstToken`]
    /// for a filler round without one, or the drafter's refusal.
    fn held_drafts(&mut self, s: *mut Stream<'_>, out: &mut [&mut [u32]]) -> Result<bool, Error> {
        let Some(want) = out.first_mut() else {
            return Ok(true);
        };
        // SAFETY: the caller's stream is live under the crate's invariants.
        let stream = unsafe { &mut *s };
        let Some(lane) = self.lanes.get(&(s as usize)) else {
            return Err(Error::NotDrafting);
        };
        if lane.filler > 0 {
            let pending = stream.pending.ok_or(Error::NoFirstToken)?;
            want.fill(pending);
            return Ok(true);
        }
        self.drafter.held(&[s], out)?;
        Ok(true)
    }

    /// Held drafts reach the target as host tokens, all streams read back in
    /// one call (fillers: the pending token).
    ///
    /// Upstream: `drafted.zig:283  fn verify`.
    // The cast below shortens the stream's lifetime to the window's.
    #[expect(
        clippy::unnecessary_cast,
        reason = "shortens the stream lifetime to the window's"
    )]
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        // a window carrying the stream's grown tree: how many nodes it offers
        for w in windows {
            if let Some(lane) = self.lanes.get_mut(&(w.stream as usize)) {
                let Some(head) = lane.tree_first else {
                    continue;
                };
                lane.offered = if w.held == 0 && !w.tokens.is_empty() && w.tokens[0] == head {
                    w.tokens.len() as u32
                } else {
                    0
                };
                lane.tree_first = None;
            }
        }
        let mut total: usize = 0;
        let mut through = self.held_on_target;
        for w in windows {
            if w.held > 0 && !w.tokens.is_empty() {
                return Err(Error::MixedDrafts);
            }
            total += w.held as usize;
            if through && w.held > 0 {
                let Some(lane) = self.lanes.get(&(w.stream as usize)) else {
                    return Err(Error::NotDrafting);
                };
                if lane.filler > 0 {
                    through = false;
                }
            }
        }
        self.last_streams.clear();
        self.last_streams
            .extend(windows.iter().map(|w| w.stream as usize));
        if total == 0 || through {
            return self.target.verify(windows, out);
        }
        // a window's held drafts become host tokens: fill them, read them all
        // back in one call, then verify the windows that carry them
        let mut tokens = vec![0u32; total];
        let mut streams: Vec<*mut Stream<'_>> = Vec::new();
        let mut ranges: Vec<(usize, Option<(usize, usize)>)> = Vec::new();
        let mut at = 0usize;
        for (i, w) in windows.iter().enumerate() {
            if w.held == 0 {
                continue;
            }
            let Some(lane) = self.lanes.get(&(w.stream as usize)) else {
                return Err(Error::NotDrafting);
            };
            let filler = lane.filler;
            let start = at;
            at += w.held as usize;
            if filler > 0 {
                for slot in &mut tokens[start..start + w.held as usize] {
                    *slot = w.pending;
                }
                if let Some(l) = self.lanes.get_mut(&(w.stream as usize)) {
                    l.filler = 0;
                }
                ranges.push((i, Some((start, start + w.held as usize))));
                continue;
            }
            streams.push(w.stream);
            ranges.push((i, Some((start, start + w.held as usize))));
        }
        if !streams.is_empty() {
            let mut rest = tokens.as_mut_slice();
            let mut last = 0usize;
            let mut outs: Vec<&mut [u32]> = Vec::with_capacity(streams.len());
            for (_, range) in &ranges {
                let Some((start, end)) = *range else { continue };
                let (_, tail) = rest.split_at_mut(start - last);
                let (part, tail) = tail.split_at_mut(end - start);
                outs.push(part);
                rest = tail;
                last = end;
            }
            self.drafter.held(&streams, &mut outs)?;
        }
        let mut swapped: HashMap<usize, (usize, usize)> = HashMap::new();
        for (i, range) in &ranges {
            if let Some(r) = *range {
                swapped.insert(*i, r);
            }
        }
        // every window's borrowed parts from local buffers, so no window
        // outlives the borrow it was built from
        let mut kept = Vec::new();
        let mut kept_ranges: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut parent_buf: Vec<i32> = Vec::new();
        let mut parent_ranges: HashMap<usize, Option<(usize, usize)>> = HashMap::new();
        let mut position_buf: Vec<u64> = Vec::new();
        let mut position_ranges: HashMap<usize, (usize, usize)> = HashMap::new();
        for (i, w) in windows.iter().enumerate() {
            if !swapped.contains_key(&i) {
                let start = kept.len();
                kept.extend_from_slice(w.tokens);
                kept_ranges.insert(i, (start, kept.len()));
            }
            let pr = w.parents.map(|ps| {
                let start = parent_buf.len();
                parent_buf.extend_from_slice(ps);
                (start, parent_buf.len())
            });
            parent_ranges.insert(i, pr);
            let start = position_buf.len();
            position_buf.extend_from_slice(w.positions);
            position_ranges.insert(i, (start, position_buf.len()));
        }
        // Declared after the buffers it borrows, so it drops first.
        let mut local: Vec<Window<'_>> = Vec::with_capacity(windows.len());
        for (i, w) in windows.iter().enumerate() {
            let tokens_here = match swapped.get(&i) {
                Some((start, end)) => &tokens[*start..*end],
                None => {
                    let (start, end) = kept_ranges[&i];
                    &kept[start..end]
                }
            };
            let (pa, pb) = position_ranges[&i];
            local.push(Window {
                stream: w.stream as *mut Stream<'_>,
                pending: w.pending,
                masks: w.masks,
                held: if swapped.contains_key(&i) { 0 } else { w.held },
                tokens: tokens_here,
                parents: parent_ranges[&i].map(|(a, b)| &parent_buf[a..b]),
                positions: &position_buf[pa..pb],
                early: w.early,
            });
        }
        self.target.verify(&local, out)
    }

    /// The target keeps from the windows it verified, position for position.
    ///
    /// Upstream: `drafted.zig:336  fn keep`.
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        if windows.len() != self.last_streams.len() {
            return Err(Error::WindowMismatch);
        }
        for (w, v) in windows.iter().zip(self.last_streams.iter()) {
            if w.stream as usize != *v {
                return Err(Error::WindowMismatch);
            }
        }
        self.target.keep(windows, paths)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.draft_requests(requests)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.drop_stream(s);
    }

    /// The drafter's proposal routing service, when it has one
    /// (drafted.zig:58 `proposal_head`).
    fn proposal_head(&self) -> Option<crate::proposal_head::Service<'static>> {
        self.drafter.proposal_head().copied()
    }

    fn has_proposal_draft(&self) -> bool {
        self.planned()
    }

    /// The routed proposal head's draft entry (drafted.zig:67 `proposal_draft`).
    fn proposal_draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.draft_requests(requests)
    }

    fn clear_proposals(&mut self, s: *mut Stream<'_>) {
        self.clear_proposals_inner(s);
    }

    fn unspeculate(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.unspeculate(s)
    }

    /// The wrapper steps prompts when the target steps, reports fill and serves
    /// taps (upstream's `steps` vtable condition).
    fn has_fill_step(&self) -> bool {
        self.target.has_fill_step() && self.target.reports_fill() && self.target.has_features()
    }

    /// The wrapper reports fill under the same condition as its stepped pass.
    fn reports_fill(&self) -> bool {
        self.target.has_fill_step() && self.target.reports_fill() && self.target.has_features()
    }

    /// One step of the target's prompt pass, then the drafter absorbs the
    /// chunk's rows.
    ///
    /// Upstream: `drafted.zig:208  fn prefillStep`.
    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        self.prefill_step_inner(s, max_rows)
    }

    /// A cancelled prompt pass forwards to the target's own cancel slot.
    ///
    /// Upstream: `drafted.zig:91  fn cancelPrefill`.
    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        if self.target.has_cancel_prefill() {
            self.target.cancel_prefill(s)
        } else {
            Ok(())
        }
    }

    /// Each held draft's chance from the drafter when the stream has a lane;
    /// false when it has none (`drafted.zig:440  fn probabilities`).
    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        if !self.lanes.contains_key(&(s as usize)) {
            return Ok(false);
        }
        self.drafter.chances(s, out)
    }

    /// A drafter-grown tree's drafts and parents, or none (`drafted.zig:446`
    /// fn tree): refused while the lane's fillers stand, and its first token
    /// kept until a verify carries it.
    fn tree(&mut self, s: *mut Stream<'_>) -> Result<Option<Held>, Error> {
        let Some(lane) = self.lanes.get(&(s as usize)) else {
            return Ok(None);
        };
        if lane.filler > 0 {
            return Ok(None);
        }
        let Some(grown) = self.drafter.tree(s)? else {
            return Ok(None);
        };
        let first = grown.tokens.as_ref().and_then(|t| t.first().copied());
        if let Some(lane) = self.lanes.get_mut(&(s as usize)) {
            lane.tree_first = first;
        }
        Ok(Some(grown))
    }

    fn alternatives(
        &mut self,
        _s: *mut Stream<'_>,
        _out: &mut [Alternative],
    ) -> Result<usize, Error> {
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Dtype, Space};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    /// Counters the mock target and drafter share with the walk.
    #[derive(Clone, Default)]
    struct Counts {
        absorbs: Rc<Cell<u32>>,
        holds: Rc<Cell<u32>>,
    }

    /// A target that does nothing but hand out a feature view.
    struct MockTarget(
        #[expect(dead_code, reason = "the counters are read through their clones")] Counts,
    );

    impl Backend for MockTarget {
        fn prefill(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
            Ok(())
        }
        fn first(&mut self, _s: *mut Stream<'_>, _position: u64) -> Result<u64, Error> {
            Ok(0)
        }
        fn queue(
            &mut self,
            _s: *mut Stream<'_>,
            _feed: Feed,
            _position: u64,
        ) -> Result<u64, Error> {
            Ok(0)
        }
        fn read(&mut self, _handle: u64) -> Result<u32, Error> {
            Ok(7)
        }
        fn verify(&mut self, _w: &[Window<'_>], _out: &mut [Verified<'_>]) -> Result<(), Error> {
            Ok(())
        }
        fn keep(&mut self, _w: &[Window<'_>], _paths: &[&[u32]]) -> Result<(), Error> {
            Ok(())
        }
        fn draft(&mut self, _r: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {}
        fn prepare_features(&mut self, _taps: &[u32]) -> Result<(), Error> {
            Ok(())
        }
        fn features(
            &mut self,
            _s: *mut Stream<'_>,
            _taps: &[u32],
            _start: u64,
            rows: u32,
        ) -> Result<Features, Error> {
            Ok(Features {
                space: Space::Host,
                dtype: Dtype::U32,
                buffer: 0,
                offset: 0,
                rows,
                row_bytes: 4,
                device: 0,
                ready: None,
                normalized: None,
            })
        }
    }

    /// A drafter that counts the absorb and hold calls it gets.
    struct MockDrafter(Counts);

    impl Drafter for MockDrafter {
        fn taps(&self) -> &[u32] {
            &[0]
        }
        fn facts(&self) -> crate::drafter::Facts<'_> {
            crate::drafter::Facts {
                depth: 2,
                step_ms: 0.5,
                ..Default::default()
            }
        }
        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
            Ok(())
        }
        fn absorb(&mut self, _items: &[Absorb<'_, '_>]) -> Result<(), Error> {
            self.0.absorbs.set(self.0.absorbs.get() + 1);
            Ok(())
        }
        fn hold(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
            self.0.holds.set(self.0.holds.get() + 1);
            Ok(())
        }
        fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
            self.hold(items)
        }
        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            _out: &mut [&mut [u32]],
        ) -> Result<(), Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// A filler round hands its pending token back, and without one the
    /// drafter's held drafts stand (drafted.zig:325).
    #[test]
    fn a_filler_round_hands_its_pending_token_back() {
        let counts = Counts::default();
        let mut x = Drafted::init(
            Box::new(MockTarget(counts.clone())),
            Box::new(MockDrafter(counts)),
        )
        .unwrap();
        let mut s = Stream::init(crate::stream::Spec::new("h", &[10, 20], 4));
        x.prefill(&mut s).unwrap();
        let key = &s as *const Stream as usize;
        x.lanes.get_mut(&key).unwrap().filler = 2;
        s.pending = Some(7);
        let mut out = [0u32; 3];
        let mut slices: [&mut [u32]; 1] = [&mut out];
        assert!(x.held_drafts(&mut s, &mut slices).unwrap());
        assert_eq!(out, [7, 7, 7]);
        // no filler: the drafter's held drafts stand (the mock leaves them)
        x.lanes.get_mut(&key).unwrap().filler = 0;
        let mut out = [9u32; 3];
        let mut slices: [&mut [u32]; 1] = [&mut out];
        assert!(x.held_drafts(&mut s, &mut slices).unwrap());
        assert_eq!(out, [9, 9, 9]);
        x.release(&mut s);
    }

    /// A prompt absorbs its rows but the last at prefill, and a draft absorbs
    /// the pending row and then holds (the port splits the round upstream fuses).
    #[test]
    fn prefill_absorbs_the_prompt_and_a_draft_absorbs_then_holds() {
        let counts = Counts::default();
        let mut x = Drafted::init(
            Box::new(MockTarget(counts.clone())),
            Box::new(MockDrafter(counts.clone())),
        )
        .unwrap();
        let mut s = Stream::init(crate::stream::Spec::new("dr", &[10, 20, 30, 40], 4));
        let sp = &mut s as *mut Stream<'_>;
        x.prefill(sp).unwrap();
        assert_eq!(counts.absorbs.get(), 1);
        let mut req = DraftRequest::new(sp, &[], 4, 5, 2);
        req.first = Some(Feed::Value(50));
        x.draft(std::slice::from_ref(&req)).unwrap();
        assert_eq!(counts.absorbs.get(), 2);
        assert_eq!(counts.holds.get(), 1);
        x.release(sp);
    }

    /// The wrapper shapes the target's facts from the drafter's
    /// (drafted.zig:99): its depth, step cost, guard and batching, the
    /// speculative switches on, the probabilities off.
    #[test]
    fn the_drafter_shapes_the_targets_facts() {
        fn base() -> Model<'static> {
            Model {
                exact_width: 16,
                ..Model::default()
            }
        }
        let counts = Counts::default();
        let x = Drafted::init(
            Box::new(MockTarget(counts.clone())),
            Box::new(MockDrafter(counts)),
        )
        .unwrap();
        let m = x.facts(base());
        assert!(m.mtp && m.speculate && !m.speculate_early && m.allocate_shared_drafts);
        assert_eq!(m.drafts, 2);
        assert_eq!(m.mtp_step_ms, 0.5);
        assert!(m.plain_guard && m.shared_heads && !m.draft_probabilities);
        assert_eq!(m.absorb_ms, 0.0);
        let narrow = Model {
            exact_width: 1,
            ..base()
        };
        assert_eq!(x.facts(narrow).drafts, 0);
        assert_eq!(x.stream_bytes(1000).unwrap(), 1000);
    }
    /// Shared counters for the fused-round and feature-sink target/drafter pair.
    #[derive(Clone, Default)]
    struct FusedCounts {
        rounds: Rc<Cell<u32>>,
        absorbs: Rc<Cell<u32>>,
        holds: Rc<Cell<u32>>,
        target_releases: Rc<Cell<u32>>,
        drafter_releases: Rc<Cell<u32>>,
    }

    /// Target mock of `drafted.zig:475`: either pulses one 4-row sink chunk
    /// (mirrored) or two prompt chunks, optionally failing after the first.
    struct FusedTarget {
        counts: FusedCounts,
        rows: [u32; 4],
        prompt_rows: [u32; 5],
        mirror_chunk: bool,
        fail_after_chunk: bool,
    }

    impl FusedTarget {
        fn one_shot(counts: FusedCounts) -> Self {
            FusedTarget {
                counts,
                rows: [1, 2, 3, 4],
                prompt_rows: [1, 2, 3, 4, 5],
                mirror_chunk: true,
                fail_after_chunk: false,
            }
        }
    }

    impl Backend for FusedTarget {
        fn prefill(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
            Ok(())
        }
        fn first(&mut self, _s: *mut Stream<'_>, _position: u64) -> Result<u64, Error> {
            Ok(0)
        }
        fn queue(
            &mut self,
            _s: *mut Stream<'_>,
            _feed: Feed,
            _position: u64,
        ) -> Result<u64, Error> {
            Ok(0)
        }
        fn read(&mut self, _handle: u64) -> Result<u32, Error> {
            Ok(7)
        }
        fn verify(&mut self, _w: &[Window<'_>], _out: &mut [Verified<'_>]) -> Result<(), Error> {
            Ok(())
        }
        fn keep(&mut self, _w: &[Window<'_>], _paths: &[&[u32]]) -> Result<(), Error> {
            Ok(())
        }
        fn draft(&mut self, _r: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {
            self.counts
                .target_releases
                .set(self.counts.target_releases.get() + 1);
        }
        fn prepare_features(&mut self, _taps: &[u32]) -> Result<(), Error> {
            Ok(())
        }
        fn features(
            &mut self,
            _s: *mut Stream<'_>,
            _taps: &[u32],
            _start: u64,
            n: u32,
        ) -> Result<Features, Error> {
            Ok(Features {
                space: Space::Host,
                dtype: Dtype::U32,
                buffer: self.rows.as_ptr() as u64,
                offset: 0,
                rows: n,
                row_bytes: 4,
                device: 0,
                ready: None,
                normalized: None,
            })
        }
        fn has_prefill_features(&self) -> bool {
            true
        }
        fn prefill_features(
            &mut self,
            s: *mut Stream<'_>,
            _taps: &[u32],
            mut sink: crate::backend::FeatureSink<'_>,
        ) -> Result<(), Error> {
            let chunks: &[(u64, u32)] = if self.mirror_chunk {
                &[(0, 4)]
            } else {
                &[(0, 3), (3, 2)]
            };
            for &(start, rows) in chunks {
                let buffer = if self.mirror_chunk {
                    self.rows.as_ptr() as u64
                } else {
                    self.prompt_rows.as_ptr() as u64
                };
                let features = Features {
                    space: Space::Host,
                    dtype: Dtype::U32,
                    buffer,
                    offset: start * 4,
                    rows,
                    row_bytes: 4,
                    device: 0,
                    ready: None,
                    normalized: None,
                };
                sink.take(s, features, start)?;
            }
            if self.fail_after_chunk {
                return Err(Error::Backend("prefill features failed".into()));
            }
            Ok(())
        }
    }

    /// Drafter mock of `drafted.zig:475` with optional fused round and warm-last.
    struct FusedDrafter {
        counts: FusedCounts,
        warm_last: bool,
        fused: bool,
        chunk_rows: Rc<RefCell<Vec<(u64, u32)>>>,
    }

    impl Drafter for FusedDrafter {
        fn taps(&self) -> &[u32] {
            &[0]
        }
        fn facts(&self) -> crate::drafter::Facts<'_> {
            crate::drafter::Facts {
                depth: 2,
                step_ms: 0.5,
                prefill_warm_last_row: self.warm_last,
                ..Default::default()
            }
        }
        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
            Ok(())
        }
        fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
            self.counts.absorbs.set(self.counts.absorbs.get() + 1);
            let mut taken = self.chunk_rows.borrow_mut();
            for item in items {
                taken.push((item.start, item.features.rows));
            }
            Ok(())
        }
        fn has_draft_round(&self) -> bool {
            self.fused
        }
        fn draft_round(
            &mut self,
            absorbs: &[Absorb<'_, '_>],
            holds: &[Hold<'_, '_>],
        ) -> Result<(), Error> {
            assert_eq!(absorbs.len(), 1);
            assert_eq!(holds.len(), 1);
            self.counts.rounds.set(self.counts.rounds.get() + 1);
            Ok(())
        }
        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
            self.counts.holds.set(self.counts.holds.get() + 1);
            Ok(())
        }
        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            _out: &mut [&mut [u32]],
        ) -> Result<(), Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {
            self.counts
                .drafter_releases
                .set(self.counts.drafter_releases.get() + 1);
        }
    }

    /// Mirrors `zig/src/core/lanes/drafted.zig:475` test "draft_round fuses
    /// absorb and hold".
    #[test]
    fn draft_round_fuses_absorb_and_hold() {
        let counts = FusedCounts::default();
        let mut x = Drafted::init(
            Box::new(FusedTarget::one_shot(counts.clone())),
            Box::new(FusedDrafter {
                counts: counts.clone(),
                warm_last: false,
                fused: true,
                chunk_rows: Rc::new(RefCell::new(Vec::new())),
            }),
        )
        .unwrap();
        let mut s = Stream::init(crate::stream::Spec::new("dr", &[10, 20, 30, 40], 4));
        let sp = &mut s as *mut Stream<'_>;
        x.prefill(sp).unwrap();
        assert_eq!(counts.absorbs.get(), 1);
        let mut req = DraftRequest::new(sp, &[], 4, 5, 2);
        req.first = Some(Feed::Value(50));
        x.draft(std::slice::from_ref(&req)).unwrap();
        assert_eq!(counts.rounds.get(), 1);
        assert_eq!(counts.absorbs.get(), 1);
        assert_eq!(counts.holds.get(), 0);
        x.release(sp);
    }

    /// Port-added walk for the `prefill_features` sink: chunks reach `take`
    /// in order, warm-last suppresses the deferred last-row absorb, and a
    /// failing streamed pass drops both drafter and target lanes.
    #[test]
    fn prefill_features_sink_delivers_chunks_and_failed_pass_drops_lanes() {
        let counts = FusedCounts::default();
        let taken = Rc::new(RefCell::new(Vec::new()));
        let mut x = Drafted::init(
            Box::new(FusedTarget {
                counts: counts.clone(),
                rows: [1, 2, 3, 4],
                prompt_rows: [1, 2, 3, 4, 5],
                mirror_chunk: false,
                fail_after_chunk: false,
            }),
            Box::new(FusedDrafter {
                counts: counts.clone(),
                warm_last: true,
                fused: false,
                chunk_rows: Rc::clone(&taken),
            }),
        )
        .unwrap();
        let mut s = Stream::init(crate::stream::Spec::new("dr", &[10, 20, 30, 40, 50], 4));
        let sp = &mut s as *mut Stream<'_>;
        x.prefill(sp).unwrap();
        assert_eq!(counts.absorbs.get(), 2);
        assert_eq!(*taken.borrow(), vec![(0, 3), (3, 2)]);
        let mut req = DraftRequest::new(sp, &[], 5, 6, 2);
        req.first = Some(Feed::Value(50));
        x.draft(std::slice::from_ref(&req)).unwrap();
        // warm-last absorbed the final prompt row in prefill, so the draft
        // round holds without a deferred last-row absorb.
        assert_eq!(counts.absorbs.get(), 2);
        assert_eq!(counts.holds.get(), 1);
        x.release(sp);

        let counts = FusedCounts::default();
        let mut x = Drafted::init(
            Box::new(FusedTarget {
                counts: counts.clone(),
                rows: [1, 2, 3, 4],
                prompt_rows: [1, 2, 3, 4, 5],
                mirror_chunk: false,
                fail_after_chunk: true,
            }),
            Box::new(FusedDrafter {
                counts: counts.clone(),
                warm_last: true,
                fused: false,
                chunk_rows: Rc::new(RefCell::new(Vec::new())),
            }),
        )
        .unwrap();
        let mut s = Stream::init(crate::stream::Spec::new("dr", &[10, 20, 30, 40, 50], 4));
        let sp = &mut s as *mut Stream<'_>;
        assert!(x.prefill(sp).is_err());
        assert!(x.lane_for_test(sp).is_none());
        assert_eq!(counts.drafter_releases.get(), 1);
        assert_eq!(counts.target_releases.get(), 1);
    }
}
