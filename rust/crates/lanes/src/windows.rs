//! A round's windows (Python `_plan_window`, `_copy_proposal`, `_allocate`):
//! forced, copied or drafted rows.
//!
//! Port of `zig/src/core/lanes/windows.zig`.

use crate::accept;
use crate::allocate;
use crate::backend::{Alternative, Verified, Window};
use crate::depth::{Probe, Who};
use crate::engine::Engine;
use crate::events::{bits, f, Value};
use crate::fill;
use crate::shape;
use crate::stream::Stream;
use crate::table::Table;
use crate::Error;

/// Upstream: `windows.zig:16  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Forced,
    Copy,
    Head,
    Fill,
    Grammar,
    None,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Forced => "forced",
            Kind::Copy => "copy",
            Kind::Head => "head",
            Kind::Fill => "fill",
            Kind::Grammar => "grammar",
            Kind::None => "none",
        }
    }
}

/// A copied continuation and its source: the stream's own context, or
/// Recall's record. Upstream: `windows.zig:56  pub const Copy`.
#[derive(Clone, Copy, Default)]
pub struct Copy {
    pub tokens: &'static [u32],
    pub recalled: bool,
}

/// One stream's window as planned, then as allocated (Python's plan lists).
/// Upstream: `windows.zig:19  pub const Plan`.
#[derive(Clone, Copy)]
pub struct Plan<'s> {
    pub stream: *mut Stream<'s>,
    /// The stream's cache length when the round started.
    pub position: u64,
    pub kind: Kind,
    /// Head drafts the backend holds.
    pub held: u32,
    /// An unseen width selected for calibration, confirmed by a matching
    /// completed round (windows.zig:32 cost_probe_rows).
    pub cost_probe_rows: Option<u32>,
    /// A depth probe's rows this round: a lone window keeps them.
    pub probe_rows: Option<u32>,
    /// Drafts known on the host (forced, copied, tree).
    pub tokens: &'static [u32],
    pub forced: &'static [u32],
    /// A tree's drafts' parents.
    pub parents: Option<&'static [i32]>,
    /// The first row of suffix-match branches (0: none; fill.zig).
    pub branch_from: u32,
    /// The planner read the head's chain back to graft branches.
    pub tried: bool,
    /// Whether the copy came from Recall's record.
    pub recalled: bool,
    /// The held drafts' tree shape (each lane's depth and rank).
    pub lanes: Option<*const shape::Shape>,
    /// The grammar's allowed bits a row, kept rows then the grammar's extra
    /// drafts (grammar_window.zig:35 apply); empty: none.
    pub masks: &'static [u32],
    /// `branch_from` names a copied continuation appended to the head
    /// (context_copy.zig; windows.zig:34).
    pub context_copy: bool,
    /// The copy is priced from cfg.copy_rate's prior (trustedCopy), else from short_rate's.
    pub copy_trusted: bool,
    /// A full priced head may free room for this continuation (windows.zig:35).
    pub deferred_copy: &'static [u32],
    /// The first row the grammar drafted itself (0: none) (grammar_window.zig:47).
    pub grammar_from: u32,
    /// Each row from branch_from: a Recall candidate grafted it (windows.zig:49).
    pub graft_recalled: &'static [bool],
}

impl Plan<'_> {
    /// Upstream: `count`.
    pub fn count(&self) -> usize {
        self.held as usize + self.tokens.len()
    }

    /// Whether window row `r` (a graft) is Recall's. Upstream: `recallRow`.
    pub fn recall_row(&self, r: usize) -> bool {
        if self.branch_from == 0 || r < self.branch_from as usize {
            return false;
        }
        let i = r - self.branch_from as usize;
        i < self.graft_recalled.len() && self.graft_recalled[i]
    }
}

/// Forced tokens first, then a copied continuation, then the head's drafts
/// (Python `_plan_window`). Upstream: `windows.zig:37  pub fn plan`.
///
/// Safety: `s` per the crate invariants; the returned slices live in the engine's
/// arena (Engine::arena's contract).
pub fn plan<'e, 's>(
    e: &mut Engine<'e>,
    s: *mut Stream<'s>,
    copied: Option<Copy>,
) -> Result<Plan<'s>, Error>
where
    's: 'e,
{
    let arena = e.arena();
    // Safety: the stream pointer, under the crate invariants.
    let stream = unsafe { &mut *s };
    if e.backend.proposals() && stream.proposal_depth == Some(0) {
        stream.drop_held();
    }
    let mut p = Plan {
        stream: s,
        position: stream.cache_len,
        kind: Kind::None,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &[],
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    };
    let queued = stream.next.take();
    if !stream.force.is_empty() {
        let width: usize = if stream.drafts {
            e.cfg.base_width.min(e.cfg.batch_rows) as usize
        } else {
            1
        };
        let take = (width - 1).min(stream.force.len());
        let forced: &'static [u32] = arena.alloc_slice_copy(&stream.force[..take]);
        stream.force.drain(..take);
        p.kind = Kind::Forced;
        p.forced = forced;
        p.tokens = forced;
    } else {
        let mut copy: Copy = match copied {
            Some(c) => c,
            None => {
                if stream.drafts {
                    copy_proposal(e, s)?
                } else {
                    Copy::default()
                }
            }
        };
        let extend = !e.cfg.root_copies
            && e.alone
            && e.cfg.context_copies
            && !copy.recalled
            && queued.as_ref().is_some_and(|q| q.count > 0);
        if !extend && crate::lone_copy::enabled(e, stream) {
            let keep = crate::lone_copy::rows(e, s, copy, true)?;
            copy.tokens = &copy.tokens[..keep];
        }
        if !copy.tokens.is_empty() && !extend {
            p.kind = Kind::Copy;
            p.recalled = copy.recalled;
            p.tokens = arena.alloc_slice_copy(copy.tokens);
        } else if stream.drafts && queued.is_some() {
            let q = queued.unwrap();
            if let Some(tokens) = &q.tokens {
                p.tokens = arena.alloc_slice_copy(tokens);
                if let Some(parents) = &q.parents {
                    if !accept::is_chain(parents) {
                        p.parents = Some(arena.alloc_slice_copy(parents));
                    }
                }
            } else {
                p.held = q.count;
                if let Some(l) = &stream.lanes {
                    // A held tree is a lone stream's (shared rounds verify chains);
                    // a chain's lanes are observed too.
                    if let Some(parents) = &q.parents {
                        if e.alone {
                            p.parents = Some(arena.alloc_slice_copy(parents));
                        } else {
                            p.held = 0;
                        }
                    }
                    if p.held > 0 {
                        p.lanes = Some(&**l as *const shape::Shape);
                    }
                }
            }
            if p.count() > 0 {
                p.kind = Kind::Head;
            }
            if extend && !copy.tokens.is_empty() {
                crate::context_copy::extend(e, &mut p, copy.tokens)?;
                if !p.context_copy && e.cfg.node_probabilities {
                    p.deferred_copy = arena.alloc_slice_copy(copy.tokens);
                }
            }
            if p.context_copy {
                // Safety: the stream pointer.
                p.copy_trusted = trusted_copy(unsafe { &*p.stream });
            }
        }
    }
    if !p.context_copy
        && e.cfg.fill_lanes > 0
        && stream.drafts
        && p.kind != Kind::Forced
        && (p.parents.is_none() || p.lanes.is_some())
    {
        fill_lanes(e, s, &mut p)?;
    }
    // a depth probe asked one draft past the priced width: this round verifies it, so its estimate can move
    if let Some(st) = stream.depth.as_mut() {
        if let Some(rows) = st.probe {
            let rows = rows.min(p.count() as i64);
            p.probe_rows = Some(u32::try_from(rows).unwrap_or(0));
            st.probe = None;
        }
    }
    crate::trail::event(
        e,
        &[
            f("ev", Value::Str("plan")),
            f("stream", Value::Str(stream.id)),
            f("kind", Value::Str(p.kind.name())),
            f("n", Value::Int(p.count() as i64)),
            f("tree", Value::Bool(p.parents.is_some())),
        ],
    )?;
    Ok(p)
}

/// The longest suffix a graft candidate's weight counts, for the context's
/// matches and Recall's alike (windows.zig:195 `longest_graft`).
const LONGEST_GRAFT: usize = 16;

/// Graft candidates: the context's while its rows land, then Recall's while
/// its do (both on a probe round); own first (windows.zig:178 `candidates`).
pub(crate) fn candidates(
    e: &Engine<'_>,
    s: *mut Stream<'_>,
    room: usize,
    probe_round: bool,
) -> Vec<fill::Proposal> {
    // Safety: the stream pointer, per the crate invariants; the recall reader
    // is the stream's own slot (mutating it does not touch the stream).
    let stream = unsafe { &*s };
    let live = stream.graft_hit >= e.cfg.fill_floor || probe_round;
    let own: Vec<fill::Proposal> = if !live {
        Vec::new()
    } else {
        fill::suffix_candidates(
            &stream.context,
            LONGEST_GRAFT,
            e.cfg.fill_match as usize,
            room,
            8,
        )
    };
    let Some(r) = stream.recall else {
        return own;
    };
    if stream.recall_hit < e.cfg.fill_floor && !probe_round {
        return own;
    }
    // Safety: the stream's Recall reader, live with the stream and not
    // aliased during this call.
    let recalled = unsafe {
        (&mut *r).candidates(
            &stream.context,
            room,
            2.max(8usize.saturating_sub(own.len())),
            LONGEST_GRAFT as u32,
        )
    };
    fill::merge(&own, &recalled)
}

/// Suffix-match branches grafted onto the planned drafts, up to cfg.fill_lanes
/// rows. Upstream: `windows.zig:86  fn fillLanes`.
fn fill_lanes<'e, 's>(
    e: &mut Engine<'e>,
    s: *mut Stream<'s>,
    p: &mut Plan<'s>,
) -> Result<(), Error> {
    let arena = e.arena();
    let first = p.count();
    // Safety: the stream pointer, per the crate invariants.
    let room = (e.cfg.fill_lanes as usize)
        .saturating_sub(1 + first)
        .min(unsafe { (*s).graft_room.map(|g| g as usize).unwrap_or(usize::MAX) });
    if room == 0 {
        return Ok(());
    }
    // Safety: the stream pointer.
    let probe_round = unsafe { (*s).rounds % 8 == 0 };
    let found = candidates(e, s, room, probe_round);
    if found.is_empty() {
        return Ok(());
    }
    // The trunk's lanes: the drafts in order for a chain, a tree's rank-0 path from
    // the pending row.
    let trunk_lanes: Vec<usize>;
    let levels = match p.lanes {
        Some(l) => {
            let mut lanes = vec![0usize; shape::MAX_DEPTH * shape::RANKS * 4];
            // Safety: the shape is the stream's own lanes, alive under the crate's
            // invariants.
            let n = shape::chain_lanes(unsafe { &*l }, &mut lanes);
            trunk_lanes = lanes;
            n
        }
        None => {
            trunk_lanes = (0..first).collect();
            first
        }
    };
    let Some(trunk) = head_trunk(e, s, p, levels)? else {
        return Ok(());
    };
    p.tried = p.held > 0;
    let b = fill::graft(
        fill::Trunk {
            tokens: &trunk.0,
            others: &trunk.1,
        },
        &found,
        room,
    );
    if b.tokens.is_empty() {
        return Ok(());
    }
    let mut parents: Vec<i32> = Vec::with_capacity(first + b.parents.len());
    if let Some(held) = p.parents {
        parents.extend_from_slice(held);
    } else {
        for k in 0..first {
            parents.push(k as i32 - 1);
        }
    }
    // A graft's parent: the pending row, a trunk level (that level's lane), or one
    // of its own rows (after the drafts).
    for &g in &b.parents {
        parents.push(if g < 0 {
            -1
        } else if (g as usize) < levels {
            trunk_lanes[g as usize] as i32
        } else {
            (first + g as usize - levels) as i32
        });
    }
    if p.held > 0 {
        p.tokens = arena.alloc_slice_copy(&b.tokens);
    } else {
        let joined: Vec<u32> = p.tokens.iter().copied().chain(b.tokens.iter().copied()).collect();
        p.tokens = arena.alloc_slice_copy(&joined);
    }
    p.parents = Some(arena.alloc_slice_copy(&parents));
    p.branch_from = (1 + first) as u32;
    p.graft_recalled = arena.alloc_slice_copy(&b.recalled);
    if p.kind == Kind::None {
        p.kind = Kind::Fill;
    }
    Ok(())
}

/// The planned drafts' trunk of `levels` lanes: host drafts as they are, held ones
/// with the head's ranks (None: unread). Upstream: `windows.zig:118  headTrunk`.
#[allow(clippy::type_complexity)]
fn head_trunk(
    e: &mut Engine<'_>,
    s: *mut Stream<'_>,
    p: &Plan<'_>,
    levels: usize,
) -> Result<Option<(Vec<u32>, Vec<[u32; 3]>)>, Error> {
    if p.held == 0 {
        return Ok(Some((p.tokens.to_vec(), Vec::new())));
    }
    let mut alts: Vec<Alternative> = (0..levels)
        .map(|_| Alternative { tokens: [0; 4], probs: [0.0; 4] })
        .collect();
    let read = e.backend.alternatives(s, &mut alts[..])?;
    if read < levels {
        return Ok(None);
    }
    let mut chain: Vec<u32> = Vec::with_capacity(levels);
    let mut others: Vec<[u32; 3]> = Vec::with_capacity(levels);
    for x in &alts[..levels] {
        chain.push(x.tokens[0]);
        others.push([x.tokens[1], x.tokens[2], x.tokens[3]]);
    }
    Ok(Some((chain, others)))
}

/// Copied spans backed by `enter_match` matching tokens (Python
/// `_copy_proposal`); the proposer owns them. Upstream: `windows.zig:134
/// pub fn copyProposal`.
///
/// Safety: `s` per the crate invariants. The returned slice is the proposer's own
/// buffer, valid until its next `propose` — upstream's exact contract — so the
/// unbounded lifetime matches it.
pub fn copy_proposal(e: &mut Engine<'_>, s: *mut Stream<'_>) -> Result<Copy, Error> {
    // The proposer's continuation is "valid until its next propose" (upstream's
    // own contract, proposer.zig:17); the unbounded return mirrors it. Sound
    // because the round consumes the slice before any further engine call.
    // Safety: the stream and its proposer, under the crate invariants. The
    // proposer's raw pointer keeps its &mut borrow apart from the reads of the
    // stream's other fields, the way upstream's ctx pointer does; the proposer
    // does not re-enter the stream.
    unsafe {
        let stream = &mut *s;
        if e.cfg.max_copy == 0
            || !stream.force.is_empty()
            || (e.cfg.root_copies && stream.root_copy_miss)
        {
            return Ok(Copy::default());
        }
        let width: u32 = if e.alone {
            stream.copy_width.unwrap_or(e.cfg.first_copy)
        } else {
            e.cfg.first_copy
        };
        // draftRoom, by field: max_new less what is emitted so far.
        let draft_room = stream.max_new as i64 - (stream.context.len() - stream.prompt_len) as i64;
        let max_draft = (width as i64).min(draft_room - 1);
        if let Some(proposer) = stream.proposer.as_deref_mut() {
            if !e.alone || e.cfg.lone_copies {
                let proposer: *mut dyn crate::proposer::Proposer = proposer;
                let priced = (*proposer).priced();
                // The proposer's own contract keeps its buffer valid until the
                // next propose (proposer.zig:17); the transmute mirrors that
                // lifetime the way upstream's pointer parameters do.
                let copied: &'static [u32] = std::mem::transmute::<&[u32], &'static [u32]>(
                    if priced {
                        let most = (e.cfg.max_copy as i64).min(draft_room - 1);
                        (*proposer).propose(&stream.context, most)
                    } else {
                        (*proposer).propose_after(&stream.context, &[], max_draft)
                    }
                    .unwrap_or(&[]),
                );
                if priced {
                    return Ok(Copy { tokens: copied, recalled: false });
                }
                let len = copied.len();
                let least = if e.alone && e.cfg.context_copies { 1 } else { 2 };
                if len >= least && (*proposer).last_match() >= e.cfg.enter_match {
                    return Ok(Copy { tokens: copied, recalled: false });
                }
            }
        }
        // Recall's continuation when its price says it should pay.
        let Some(reader) = stream.recall else {
            return Ok(Copy::default());
        };
        if max_draft < 2 {
            return Ok(Copy::default());
        }
        let got = (*reader).propose(&stream.context, max_draft as usize, stream.rounds);
        // Safety: the reader's buffer is valid until its next propose, and this
        // round consumes it first (upstream's exact contract).
        let got: &'static [u32] = std::mem::transmute::<&[u32], &'static [u32]>(got);
        if got.len() >= 2 {
            Ok(Copy { tokens: got, recalled: true })
        } else {
            Ok(Copy::default())
        }
    }
}

/// Upstream: `windows.zig:143  pub fn copyAhead` — the depth rule's probe body.
///
/// # Safety
///
/// `ptr` is the engine `probe` built; `who.stream` its own stream.
pub unsafe fn copy_ahead(ptr: *mut core::ffi::c_void, who: *mut Who) -> bool {
    // Safety: the probe pairs this engine with its streams by construction.
    unsafe {
        let e = &mut *(ptr as *mut Engine<'_>);
        let stream = (*who).stream.expect("the probe sees a stream");
        if e.cfg.root_copies {
            return false;
        }
        let copied = match copy_proposal(e, stream) {
            Ok(c) => c,
            Err(_) => return false,
        };
        // a copy its price leaves off takes no round: the head drafts its own depth
        if crate::lone_copy::enabled(e, &*stream) {
            return crate::lone_copy::rows(e, stream, copied, false)
                .map(|keep| keep > 0)
                .unwrap_or(!copied.tokens.is_empty());
        }
        !copied.tokens.is_empty()
    }
}

/// Upstream: `windows.zig:150  pub fn probe`.
pub fn probe(e: &mut Engine<'_>) -> Probe {
    Probe {
        ptr: e as *mut Engine<'_> as *mut core::ffi::c_void,
        copy: copy_ahead,
    }
}

/// Upstream: `windows.zig:154  pub fn who`.
///
/// # Safety
///
/// `s` per the crate invariants; the Who points into the stream's own state.
pub unsafe fn who(s: *mut Stream<'_>) -> Who {
    unsafe {
        let stream = &mut *s;
        // The stream pointer erases to 'static like every cross-link in the core
        // (the crate's invariants own its lifetime; see lib.rs).
        let s: *mut Stream<'static> = std::mem::transmute(s);
        Who {
            state: &mut stream.depth,
            sampled: stream.sampling.is_some(),
            draft_room: stream.draft_room(),
            finished: stream.finished,
            forced: !stream.force.is_empty(),
            granted: stream.granted,
            gain: stream.grant_gain,
            grant_short: stream.grant_short,
            lone: false,
            stream: Some(s),
        }
    }
}

/// The weight a stream's copy history keeps a round, so its copies' landing
/// rate follows its content (windows.zig:378).
const COPY_DECAY: f64 = 0.9;

/// A context match this long earns `cfg.copy_rate`'s prior (windows.zig:381).
pub const LONG_MATCH: i64 = 20;
/// A copy out of the prompt this early in the reply earns it too.
pub const EARLY_REPLY: usize = 64;
/// Any other copy's prior (windows.zig:386).
const SHORT_RATE: f64 = 0.08;

/// A copy window's history weighs this many rows of `cfg.copy_rate`'s prior
/// before the stream's own copies teach it (windows.zig:421).
const COPIED_PRIOR: f64 = 4.0;

/// A copy after a long match, or out of the prompt within the reply's first
/// `EARLY_REPLY` tokens. Upstream: `windows.zig:388  fn trustedCopy`.
fn trusted_copy(s: &Stream<'_>) -> bool {
    let Some(pr) = s.proposer.as_deref() else {
        return true;
    };
    if pr.last_match() >= LONG_MATCH {
        return true;
    }
    let Some(at) = pr.last_end() else {
        return false;
    };
    at <= s.prompt_len && s.context.len().saturating_sub(s.prompt_len) < EARLY_REPLY
}

/// A stream's copy history from its prior: sixteen rows' worth, `cfg.copy_rate`'s
/// share (trusted) or `SHORT_RATE`'s landed. Upstream: `windows.zig:396`.
fn copy_prime(e: &Engine<'_>, s: &mut Stream<'_>, trusted: bool) {
    let i = usize::from(trusted);
    if s.copy_landed[i] >= 0.0 {
        return;
    }
    let rate = if trusted { e.cfg.copy_rate } else { SHORT_RATE };
    s.copy_landed[i] = 16.0 * rate;
    s.copy_broke[i] = 16.0 * (1.0 - rate);
}

/// A copied row's landing rate for this stream's trusted copies or the others'.
/// Upstream: `windows.zig:404  pub fn copyRate`.
pub fn copy_rate(e: &Engine<'_>, s: &mut Stream<'_>, trusted: bool) -> f64 {
    copy_prime(e, s, trusted);
    let i = usize::from(trusted);
    s.copy_landed[i] / (s.copy_landed[i] + s.copy_broke[i])
}

/// A verified copy of `offered` rows (anchor landed), `kept` landing; a trusted
/// one teaches both histories. Upstream: `windows.zig:412  pub fn observeCopy`.
///
/// # Safety
///
/// `s` is a live stream, not shared with another mutable reference.
pub unsafe fn observe_copy(
    e: &Engine<'_>,
    s: *mut Stream<'_>,
    trusted: bool,
    kept: u64,
    offered: u64,
) {
    // Safety: the caller holds the live stream.
    let stream = unsafe { &mut *s };
    for which in [false, true] {
        if which && !trusted {
            continue;
        }
        copy_prime(e, stream, which);
        let i = usize::from(which);
        stream.copy_landed[i] =
            COPY_DECAY * stream.copy_landed[i] + kept as f64;
        stream.copy_broke[i] = COPY_DECAY * stream.copy_broke[i]
            + f64::from(kept < offered);
    }
}

/// A copy window's row landing rate for this stream and source.
/// Upstream: `windows.zig:427  pub fn copiedRate`.
pub fn copied_rate(e: &Engine<'_>, s: &mut Stream<'_>, recalled: bool) -> f64 {
    let i = usize::from(recalled);
    if s.copied_landed[i] < 0.0 {
        s.copied_landed[i] = COPIED_PRIOR * e.cfg.copy_rate;
        s.copied_broke[i] = COPIED_PRIOR * (1.0 - e.cfg.copy_rate);
    }
    s.copied_landed[i] / (s.copied_landed[i] + s.copied_broke[i])
}

/// A verified copy window of `offered` rows, `kept` landing: its source's
/// counters, then its own rate's history. Upstream: `windows.zig:438
/// pub fn observeCopied`.
pub fn observe_copied(
    e: &Engine<'_>,
    s: &mut Stream<'_>,
    recalled: bool,
    kept: usize,
    offered: usize,
) {
    if recalled {
        if let Some(r) = s.recall {
            // Safety: the stream's recall reader, live with the stream.
            unsafe {
                (*r).observe(offered as i64, kept as i64, s.rounds);
            }
        }
    } else if let Some(pr) = s.proposer.as_deref_mut() {
        pr.observe(offered as i64, kept as i64);
    }
    // a lone priced stream keeps the history its copies' chances come from
    if !e.cfg.own_copy_rates && !crate::lone_copy::enabled(e, s) {
        return;
    }
    let _ = copied_rate(e, s, recalled);
    let i = usize::from(recalled);
    s.copied_landed[i] = COPY_DECAY * s.copied_landed[i] + kept as f64;
    s.copied_broke[i] = COPY_DECAY * s.copied_broke[i]
        + f64::from(kept < offered);
}

/// Whether any of a round's streams draws keyed samples (its rows carry their
/// host work). Upstream: `windows.zig:249  pub fn anySampled`.
pub fn any_sampled(plans: &[Plan<'_>]) -> bool {
    plans.iter().any(|p| {
        // Safety: the plan's stream is live under the crate invariants.
        unsafe { (*p.stream).sampling.is_some() }
    })
}

/// `cfg.plain_streams`: a shared round this wide drafts none, its copies
/// included (each window its pending row). Upstream: `windows.zig:250
/// fn plainCopies`.
fn plain_copies(e: &Engine<'_>, plans: &mut [Plan<'_>]) {
    if e.cfg.plain_streams == 0 || plans.len() < e.cfg.plain_streams as usize {
        return;
    }
    for p in plans.iter_mut() {
        if p.kind == Kind::Copy {
            *p = Plan {
                stream: p.stream,
                position: p.position,
                kind: Kind::None,
                held: 0,
                cost_probe_rows: None,
                probe_rows: None,
                tokens: &[],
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
            };
        }
    }
}

/// Trim draft prefixes by landing probability to the shared width with the most
/// expected tokens a ms. Upstream: `windows.zig:159  pub fn allocate`.
pub fn allocate(e: &mut Engine<'_>, plans: &mut [Plan<'_>]) -> Result<(), Error> {
    plain_copies(e, plans);
    if let Some(mut t) = e.trim.take() {
        let result = trimmed(e, plans, t.as_mut());
        e.trim = Some(t);
        return result;
    }
    let arena = e.arena();
    let mut fixed: Vec<u32> = Vec::with_capacity(plans.len());
    let mut owned: Vec<Vec<f64>> = Vec::with_capacity(plans.len());
    let mut cuts: Vec<Option<usize>> = Vec::with_capacity(plans.len());
    let logging = e.log.is_some();
    let mut first_id = String::new();
    for (i, p) in plans.iter().enumerate() {
        let (prior, id) = unsafe {
            let st = &*p.stream;
            (st.draft_chances_cut, st.id)
        };
        if logging && i == 0 {
            first_id.push_str(id);
        }
        unsafe {
            (*p.stream).draft_chances_cut = None;
        }
        let n = p.count();
        let mut mark = None;
        if p.kind == Kind::Forced || n == 0 {
            fixed.push(1 + if p.kind == Kind::Forced { n as u32 } else { 0 });
            owned.push(Vec::new());
        } else if p.kind == Kind::Copy {
            fixed.push(1);
            let rate = if e.cfg.own_copy_rates {
                // Safety: the plan's stream is live under the crate invariants.
                copied_rate(e, unsafe { &mut *p.stream }, p.recalled)
            } else {
                e.cfg.copy_rate
            };
            owned.push(allocate::chain_probabilities(&[rate], n));
        } else {
            fixed.push(1);
            let chances = match plan_chances(e, p, n) {
                Ok(v) => v,
                Err(err) => {
                    unsafe {
                        (*p.stream).draft_chances_cut = prior;
                    }
                    return Err(err);
                }
            };
            mark = unsafe { (*p.stream).draft_chances_cut };
            let controls = crate::mtp_policy::Controls {
                cap: Some(e.cfg.most_drafts),
                floor: e.cfg.draft_confidence,
            };
            let mut chances = chances;
            if p.kind == Kind::Head && e.cfg.draft_confidence.is_some() {
                let keep = controls.prefix(&chances);
                chances.truncate(keep);
            }
            owned.push(chances);
        }
        cuts.push(mark);
        unsafe {
            (*p.stream).draft_chances_cut = prior;
        }
    }
    if e.cfg.allocate_shared_drafts {
        for (i, (p, chances)) in plans.iter().zip(owned.iter()).enumerate() {
            // Safety: the plan's stream is live under the crate invariants.
            let s = unsafe { &mut *p.stream };
            if p.kind == Kind::Copy || p.context_copy {
                s.draft_chances.clear();
                s.draft_chances_cut = None;
                continue;
            }
            if p.kind != Kind::Head || chances.is_empty() {
                continue;
            }
            s.draft_chances.clear();
            s.draft_chances.extend_from_slice(chances);
            s.draft_chances_cut = cuts[i].map(|first| first.min(chances.len()));
        }
    }
    let probs: Vec<&[f64]> = owned.iter().map(|v| v.as_slice()).collect();
    // Safety: the plans' streams are the engine's own.
    let sampled = plans
        .iter()
        .any(|p| unsafe { (*p.stream).sampling.is_some() });
    let untimed = Table::new();
    let explicit = e.cfg.draft_confidence.is_some();
    let most = plans.len().max(e.cfg.batch_rows as usize) as u64;
    let live = plans.len() == 1 && crate::lone_costs::enabled(e, &plans[0]);
    let mut _own = Table::new();
    let mut _trial: Option<u32> = None;
    let mut counts = if live {
        if !unsafe { (*plans[0].stream).prices_seeded } {
            // Safety: the stream pointer, under the crate invariants.
            let sref = unsafe { &mut *plans[0].stream };
            sref.prices_seeded = true;
            let who = unsafe { who(plans[0].stream) };
            let _ = e.rule.rates(who);
            let kept = crate::lone_costs::slot(&mut e.lone_kept, sref);
            let kept = kept.as_ref();
            crate::lone_costs::seed(kept, sref);
        }
        let pick = crate::lone_costs::choose(e, &mut plans[0], probs[0], 0, false);
        _own = pick.prices;
        _trial = pick.trial;
        if let Some(rows) = pick.trial {
            plans[0].cost_probe_rows = Some(rows);
        }
        pick.counts
    } else if explicit {
        allocate::allocate_drafts(
            &fixed,
            &probs,
            &untimed,
            0.0,
            most,
            allocate::HeadCost {
                row_ms: 0.0,
                least_rows: 0,
                ..allocate::HeadCost::default()
            },
        )
    } else {
        match e.rule.verify_price(plans.len(), sampled) {
        // the verify price pairs the draft curve with the measured head
        Some(p) => allocate::allocate_drafts(
            &fixed,
            &probs,
            &e.cfg.shared_costs,
            p.fixed,
            e.rule.row_cost.cap_rows(plans.len(), sampled, most),
            allocate::HeadCost {
                plain_ms: Some(p.plain),
                row_ms: p.row,
                least_rows: e.rule.row_cost.least_rows(plans.len(), sampled),
                ..allocate::HeadCost::default()
            },
        ),
        None => {
            let overhead = e.rule.overhead_ms(plans.len(), sampled);
            allocate::allocate_drafts(
                &fixed,
                &probs,
                &e.cfg.shared_costs,
                overhead,
                most,
                allocate::HeadCost {
                    row_ms: e.rule.row_cost.extra_ms(plans.len(), sampled),
                    least_rows: e.rule.row_cost.least_rows(plans.len(), sampled),
                    ..allocate::HeadCost::default()
                },
            )
        }
        }
    };
    if live {
        keep_probe(&plans[0], &mut counts);
        let mut expected: f64 = 1.0;
        for &chance in &probs[0][..(counts[0] as usize).min(probs[0].len())] {
            expected += chance;
        }
        let ms = _own.get(1 + i64::from(counts[0]));
        crate::trail::event(
            e,
            &[
                f("ev", Value::Str("lone-price")),
                f("stream", Value::Str(&first_id)),
                f("rows", Value::Int(i64::from(counts[0]) + 1)),
                f("expected", bits(expected)),
                f("ms", ms.map_or(Value::Null, bits)),
                f("probe", Value::Bool(_trial.is_some())),
            ],
        )?;
    }
    for (p, (&chances, &c)) in plans.iter_mut().zip(probs.iter().zip(counts.iter())) {
        if p.kind == Kind::Head {
            // Safety: the stream pointer.
            unsafe {
                let s = &mut *p.stream;
                s.granted = Some(c);
                if e.cfg.granted_depth {
                    s.grant_short = c < p.count() as u32;
                    let mut gain = 0.0;
                    for chance in &chances[..(c as usize).min(chances.len())] {
                        gain += *chance;
                    }
                    s.grant_gain = Some(gain);
                }
            }
        }
        if p.kind == Kind::Forced || p.count() == 0 || c == p.count() as u32 {
            continue;
        }
        // cut.prefix keeps the held prefix, host drafts and graft metadata in
        // one row numbering (windows.zig:351 -> window_cut.zig:4).
        crate::window_cut::prefix(arena, p, c);
    }
    if plans.len() == 1 && !plans[0].deferred_copy.is_empty() {
        let copy = plans[0].deferred_copy;
        plans[0].deferred_copy = &[];
        let before = plans[0].count();
        if before > 0 {
            crate::context_copy::extend(e, &mut plans[0], copy)?;
        }
        if plans[0].context_copy {
            // Safety: the stream pointer.
            plans[0].copy_trusted = trusted_copy(unsafe { &*plans[0].stream });
            return allocate(e, plans);
        }
    }
    if e.log.is_some() {
        let rows: Vec<Value<'_>> = plans
            .iter()
            .map(|p| {
                Value::List(arena.alloc_slice_copy(&[
                    Value::Str(p.kind.name()),
                    Value::Int(p.count() as i64),
                ]))
            })
            .collect();
        crate::trail::event(
            e,
            &[
                f("ev", Value::Str("alloc")),
                f("plans", Value::List(arena.alloc_slice_copy(&rows))),
            ],
        )?;
    }
    Ok(())
}

/// A context copy's appended rows: each its parent's chance times the stream's
/// copy rate; the drafts keep their own. Upstream: `windows.zig:449  fn planChances`.
fn plan_chances(e: &mut Engine<'_>, p: &Plan<'_>, n: usize) -> Result<Vec<f64>, Error> {
    if !p.context_copy || p.branch_from == 0 || p.parents.is_none() || n < p.branch_from as usize {
        return node_chances(e, p.stream, n);
    }
    let drafts = p.branch_from as usize - 1;
    let mut out = vec![0.0f64; n];
    if drafts > 0 {
        out[..drafts].copy_from_slice(&node_chances(e, p.stream, drafts)?);
    }
    // Safety: the stream pointer.
    let rate = copy_rate(e, unsafe { &mut *p.stream }, p.copy_trusted);
    let parents = p.parents.unwrap();
    for i in drafts..n {
        let parent = parents[i];
        out[i] = rate * if parent >= 0 { out[parent as usize] } else { 1.0 };
    }
    Ok(out)
}

/// The head's chance for each held draft, else chain chances from the stream's
/// per-depth acceptance. Upstream: `windows.zig:204  pub fn nodeChances`.
fn node_chances(e: &mut Engine<'_>, s: *mut Stream<'_>, n: usize) -> Result<Vec<f64>, Error> {
    if e.cfg.node_probabilities && e.backend.has_probabilities() {
        let mut out = vec![0.0f64; n];
        if e.backend.probabilities(s, &mut out)? {
            return Ok(out);
        }
    }
    if e.cfg.draft_confidence.is_some() {
        return Err(Error::Backend("NoDraftProbabilities".into()));
    }
    // Safety: the stream pointer.
    let who = unsafe { who(s) };
    let rates = e.rule.rates(who)?.to_vec();
    Ok(allocate::chain_probabilities(&rates, n))
}

/// The window's rows, parents and keyed positions, ready for the backend.
/// Upstream: `windows.zig:216  pub fn build`.
///
/// Safety: the plan's stream pointer; the window's slices live in the arena.
pub fn build<'e, 's>(e: &mut Engine<'e>, p: &Plan<'s>, early: bool) -> Result<Window<'static>, Error> {
    let arena = e.arena();
    let rows = 1 + p.count();
    let parent_rows = accept::row_parents(rows, p.parents);
    let ds = accept::depths(&parent_rows)?;
    let parents: &'static [i32] = if p.parents.is_some() {
        arena.alloc_slice_copy(&parent_rows)
    } else {
        &[]
    };
    let positions: &'static mut [u64] =
        arena.alloc_slice_fill_with(rows, |i| p.position + 1 + ds[i] as u64);
    // Safety: the stream pointer.
    let pending = unsafe { (*p.stream).pending.expect("a round's stream holds a pending token") };
    // The window's stream pointer erases like every cross-link in the core.
    let stream: *mut Stream<'static> = unsafe { std::mem::transmute(p.stream) };
    Ok(Window {
        stream,
        pending,
        held: p.held,
        masks: p.masks,
        tokens: p.tokens,
        parents: if p.parents.is_some() { Some(parents) } else { None },
        positions,
        early,
    })
}

/// The grammar walks a plan's rows and keeps what an accepted path can use:
/// held drafts become host tokens, the kept tokens (and the grammar's own
/// extra drafts) replace the plan's, its parents follow, and each row's allowed
/// bits ride the window.
///
/// Upstream: `windows.zig:558  pub const constrain` ->
/// `grammar_window.zig:62  pub fn constrain`.
///
/// # Errors
/// The matcher's refusal, or [`Error::HeldDraftsUnreadable`] when held drafts
/// cannot be read.
pub fn constrain(e: &mut Engine<'_>, p: &mut Plan<'_>) -> Result<(), Error> {
    crate::grammar_window::constrain(e, p)
}

/// Upstream: `windows.zig:226  pub fn rowParents`.
pub fn row_parents(e: &mut Engine<'_>, w: &Window<'_>) -> Result<&'static [i32], Error> {
    match w.parents {
        // The window's arena slices are unbounded (Engine::arena's contract).
        Some(p) => Ok(unsafe { std::mem::transmute::<&[i32], &'static [i32]>(p) }),
        None => Ok(e.arena().alloc_slice_copy(&accept::row_parents(w.rows(), None))),
    }
}

/// The rows' tokens: the pending one, then the drafts (held drafts as the backend
/// read them back). Upstream: `windows.zig:232  pub fn tokens`.
pub fn tokens(e: &mut Engine<'_>, w: &Window<'_>, o: &Verified<'_>) -> &'static [u32] {
    let arena = e.arena();
    let out: &'static mut [u32] = arena.alloc_slice_fill_default(w.rows());
    out[0] = w.pending;
    out[1..1 + w.held as usize].copy_from_slice(&o.drafts[..w.held as usize]);
    out[1 + w.held as usize..].copy_from_slice(w.tokens);
    out
}

/// A family's row policy decides each head window's drafts (lanes/trim.zig);
/// other windows run whole.
///
/// Upstream: `windows.zig:267  fn trimmed`.
fn trimmed(
    e: &mut Engine<'_>,
    plans: &mut [Plan<'_>],
    t: &mut dyn crate::trim::Trim,
) -> Result<(), Error> {
    let arena = e.arena();
    let asks: Vec<crate::trim::Window> = plans
        .iter()
        .map(|p| crate::trim::Window {
            stream: unsafe {
                std::mem::transmute::<*mut Stream<'_>, *mut Stream<'static>>(p.stream)
            },
            drafted: p.kind == Kind::Head,
            rows: (1 + p.count()) as u32,
            parents: p.parents,
        })
        .collect();
    let mut out: Vec<crate::trim::Choice> = plans
        .iter()
        .map(|p| crate::trim::Choice {
            count: p.count() as u32,
            nodes: None,
        })
        .collect();
    t.choose(&asks, e.alone && plans.len() == 1, &mut out)?;
    for (p, c) in plans.iter_mut().zip(out) {
        if p.kind != Kind::Head {
            continue;
        }
        if let Some(nodes) = c.nodes {
            if p.parents.is_none() || p.held > 0 {
                return Err(Error::TrimNodesNeedTree);
            }
            let sub = crate::trim::select(p.tokens, p.parents.unwrap(), &nodes)?;
            crate::window_cut::selected(arena, p, &nodes);
            p.tokens = arena.alloc_slice_copy(&sub.tokens);
            let rows = crate::accept::row_parents(1 + sub.tokens.len(), Some(&sub.parents));
            p.parents = if crate::accept::is_chain(&rows) {
                None
            } else {
                Some(arena.alloc_slice_copy(&sub.parents))
            };
        } else {
            crate::window_cut::prefix(arena, p, c.count);
        }
        if p.count() == 0 {
            p.kind = Kind::None;
        }
    }
    Ok(())
}

/// Raise the allocated count to a probe the depth rule asked for.
///
/// Upstream: `windows.zig:376  pub fn keepProbe`.
pub fn keep_probe(p: &Plan<'_>, counts: &mut [u32]) {
    if let Some(rows) = p.probe_rows {
        if rows > counts[0] {
            counts[0] = rows;
        }
    }
}
