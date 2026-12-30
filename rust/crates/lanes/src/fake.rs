//! A host-only test backend whose tokens depend on all fed history, so a rollback
//! or position mistake changes them.
//!
//! Port of `zig/src/core/lanes/fake.zig` — the engine tests' target. The stream
//! cache is a plain history keyed by the stream's address, exactly like upstream's
//! pointer-keyed map; the draw paths destructure the fake's fields so the lane's
//! borrow and the token draw's stay disjoint.

use crate::accept;
use crate::backend::{
    Backend, Begun, DecideError, DraftRequest, Dtype, Features, Feed, Piece, Space, Verified,
    Window,
};
use crate::stream::Stream;
use crate::Error;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use tensorfold_engine::{key_bits, LogprobRow, Sampling};

/// A stream-aware prefill hook: (stream, chunk index).
pub type PrefillStreamHook = Box<dyn for<'a> FnMut(*mut Stream<'a>, usize)>;
/// A stream hook returning a result.
pub type StreamResultHook<T> =
    Box<dyn for<'a> FnMut(*mut Stream<'a>) -> Result<T, Error> + Send>;
/// The optional `held` slot's reader hook.
pub type HeldDraftsHook = Box<
    dyn for<'a> FnMut(*mut Stream<'a>, &mut [&mut [u32]]) -> Result<bool, Error> + Send,
>;
/// The optional `draft_capacity` slot's hook.
pub type DraftCapacityHook = Box<dyn for<'a> FnMut(*mut Stream<'a>) -> u32 + Send>;

pub type ReserveTake = Box<dyn FnMut(*mut Stream<'_>) -> Result<(), Error>>;
/// The reserve callback that returns a released lane's caches.
pub type ReserveGive = Box<dyn FnMut(*mut Stream<'_>)>;

/// Where a lane's caches come from: taken before its prompt goes in, given
/// back once it is released.
///
/// Upstream: `fake.zig:47  pub const Reserve` (its ctx/callbacks become boxed
/// closures; a refusal, such as `LaneMemory`, stops the prompt pass).
pub struct Reserve {
    pub take: ReserveTake,
    pub give: ReserveGive,
}

/// A test backend's score hook (upstream's vtable score override).
pub type ScoreHook =
    Box<dyn FnMut(&[u32], &[u32], &mut [f64], bool) -> Result<f64, Error> + Send>;
/// A test backend's decide hook (upstream's vtable decide override).
pub type DecideHook = Box<
    dyn FnMut(&[u32], &[&[u32]], &[usize], &[u32], &mut [f64]) -> Result<(), DecideError> + Send,
>;

/// Upstream: `fake.zig:12  pub const vocab = 97`.
pub const VOCAB: u32 = 97;

/// The fake target's draw after `history` at `position` (keyed noise when sampled).
/// Upstream: `fake.zig:15  pub fn next`.
pub fn next(history: &[u32], s: Option<Sampling>, position: u64) -> u32 {
    let mut sum: u64 = 0;
    for &t in history {
        sum = sum.wrapping_add(t as u64);
    }
    let mut token =
        (sum.wrapping_mul(7).wrapping_add(history.len() as u64 * 3) % VOCAB as u64) as u32;
    if let Some(st) = s {
        token = (token + (key_bits(st.seed, position, 0) % 5) as u32) % VOCAB;
    }
    token
}

/// The fake target's row after `history` for `pick`, a function of the history as
/// logits are; best ids from the pick. Upstream: `fake.zig:21  pub fn rowAt`.
pub fn row_at(history: &[u32], pick: u32, count: u8) -> LogprobRow {
    let mut sum: u64 = 0;
    for &t in history {
        sum = sum.wrapping_add(t as u64);
    }
    let base = -((sum % 50) as f32) / 64.0;
    let mut r = LogprobRow { token: pick, logprob: base, count, ..LogprobRow::default() };
    for i in 0..count as usize {
        r.ids[i] = (pick + i as u32) % VOCAB;
        r.logprobs[i] = base - i as f32;
    }
    r
}

/// Structured output's draw: the first allowed token from the target's own (a
/// function of the row and its bits).
///
/// Upstream: `fake.zig:404  fn allowed`.
fn allowed(token: u32, mask: &[u32]) -> Result<u32, Error> {
    if mask.is_empty() {
        return Ok(token);
    }
    for i in 0..VOCAB {
        let t = (token + i) % VOCAB;
        if crate::grammar::allows(mask, t as usize) {
            return Ok(t);
        }
    }
    Err(Error::Backend("NoAllowedToken".into()))
}

/// `targetNext` with the fake's controls taken by value/reference, so the callers
/// can hold a lane borrow at the same time. Upstream: `fake.zig:44  fn targetNext`.
fn target_next(
    cycle_after: Option<usize>,
    probe_prompt: usize,
    pattern: &[u32],
    answer_cycles: bool,
    history: &[u32],
    sampling: Option<Sampling>,
    position: u64,
) -> u32 {
    if let Some(start) = cycle_after {
        if history.len() >= probe_prompt {
            let reply = &history[probe_prompt..];
            if let Some(close) = reply.iter().position(|&t| t == 91) {
                if reply.len() == close + 1 {
                    return 92;
                }
                let after = reply.len() - close - 2;
                if answer_cycles {
                    let answer = [21u32, 22, 23];
                    return answer[after % 3];
                }
                let answer = [40u32, 41, 42, 96];
                return answer[after.min(3)];
            }
            if reply.len() >= start {
                return pattern[(reply.len() - start) % pattern.len()];
            }
        }
    }
    next(history, sampling, position)
}

#[derive(Default)]
struct Lane {
    /// The stream's cache: prompt and fed tokens.
    history: Vec<u32>,
    /// Drafts for the next round.
    held: Vec<u32>,
    /// The history length before the last verify.
    base: usize,
    /// The last verify's row tokens.
    rows: Vec<u32>,
    /// Prompt chunks a stepped prefill has run.
    filled: usize,
    filling: bool,
    /// Prompt rows a kept state stood in for (fake.zig:43 `restored`).
    restored: u32,
}

/// Upstream: `fake.zig:40  pub const Fake`.
pub struct Fake {
    lanes: HashMap<usize, Lane>,
    /// Handle -> token.
    drawn: Vec<u32>,
    rounds: u64,
    pub cycle_after: Option<usize>,
    pub probe_prompt: usize,
    pub pattern: Vec<u32>,
    pub answer_cycles: bool,
    pub prefill_chunks: usize,
    pub prefill_count: usize,
    /// The next this many `piece` calls fail with `Unbound`.
    pub fail_pieces: usize,
    /// `prefill_many` calls that took their streams (batched()).
    pub many_passes: usize,
    /// Streams those calls prefilled.
    pub many_streams: usize,
    /// The next this many `pieces` calls fail with `Unbound` (run_backend()).
    pub fail_runs: usize,
    /// `pieces` calls that ran.
    pub runs: usize,
    /// The reason `begin` reports its resume stopped short.
    pub begun_why: Option<tensorfold_core::why::Why>,
    /// A finite ring of draws (GLM's): a slot still holding an unread draw
    /// refuses the next one.
    pub ring_len: Option<usize>,
    /// The ring's slots (the draw each holds).
    ring: Vec<RingSlot>,
    /// The slot the next draw takes.
    ring_at: usize,
    /// This handle's read fails with `GpuFailed`.
    pub fail_read: Option<u64>,
    /// The last verify's streams drew keyed samples.
    pub last_sampled: bool,
    /// Prompt pieces run (`pieceBackend`).
    pub pieces_run: usize,
    /// Prompts whose last token joined a round (`joinBackend`).
    pub joins: usize,
    /// Head drafts a round right before one wrong (`None`: one in five
    /// wrong). Upstream `fake.zig:97  head_accepts`.
    pub head_accepts: Option<usize>,
    /// `draft` calls, and the most requests one took.
    pub drafts_calls: usize,
    pub drafts_most: usize,
    /// Backend keep calls, including fully accepted lone windows when opted in.
    pub keep_calls: usize,
    /// Of those, windows kept whole.
    pub full_keeps: usize,
    /// A kept state is refused as a backend refuses one: `reuse_failed`,
    /// prefilled from 0 (upstream fake.zig:76 `refuse_restores`).
    pub refuse_restores: bool,
    /// The one kept position whose restore fails (`refuse_restore_at`).
    pub refuse_restore_at: Option<u32>,
    pub prefill_hook: Option<Box<dyn FnMut(usize)>>,
    /// Where a new lane's caches come from, and where they go on release.
    /// Upstream: `fake.zig:80  reserve`.
    pub reserve: Option<Reserve>,
    /// The stream-aware hook (upstream's `prefill_hook(ctx, s, chunk)`: a test
    /// walks warm passes and stream fields the chunk index alone cannot name).
    pub prefill_stream_hook: Option<PrefillStreamHook>,
    /// Upstream: `fake.zig:81  fail_round` — this round's verify fails with
    /// GpuFailed, as a round the GPU fails does.
    pub fail_round: Option<u64>,
    /// Upstream: `fake.zig:79  release_hook` — runs after a stream's release
    /// (the port drops the ctx/stream parameters the tests do not read).
    pub release_hook: Option<Box<dyn FnMut() + Send>>,
    /// A test seam for a backend wrapper's `verify` hook (the lone-driver
    /// gated walk): called with the window count before the round runs.
    /// Port-added test hook (upstream wraps the vtable).
    pub verify_hook: Option<Box<dyn FnMut(usize) + Send>>,
    /// A test seam seeing each verify's windows (the grammar_parallel mixed
    /// walk inspects their masks). Port-added test hook (upstream wraps the
    /// vtable).
    pub verify_windows_hook: Option<VerifyWindowsHook>,
    /// Whether the optional embedding/readout_finish slots stand
    /// (upstream test wrappers fill the vtable slots).
    pub embedding_supported: bool,
    pub readout_finish_supported: bool,
    /// The target fills prompts a chunk a call (`prefill_step`), as upstream's
    /// `target.stepped()` (fake.zig:140).
    stepped_prefill: bool,
    /// Several prompts in one pass (`prefill_many`).
    batched_prefill: bool,
    /// `prefill_many` beside `prefill_step` with `many_rows = 8`.
    batched_steps: bool,
    /// `begin`/`piece`/`finish` slots stand.
    piece_support: bool,
    /// `join` slot stands (with `piece_support`).
    join_support: bool,
    /// `pieces` batch slot stands.
    pieces_support: bool,
    /// `finals` batch slot stands.
    finals_support: bool,
    /// The fake's prompt chunk arithmetic is invariant under a scheduler cut
    /// (upstream's `Fake.stepped().chunk_invariant = true`; the plain fake too).
    pub chunk_invariant: bool,
    /// The backend reports fill progress (upstream's `reports_fill = true`; a
    /// test may hide it to model a backend that reports none).
    pub reports_fill: bool,
    /// Prefill refuses a sampled stream (Error::Backend("sampling refused")).
    pub refuse_sampled: bool,
    /// A test backend's score hook (upstream's vtable score override).
    pub score_hook: Option<ScoreHook>,
    /// A test backend's decide hook (upstream's vtable decide override).
    pub decide_hook: Option<DecideHook>,
    /// Prefill past this many live lanes fails with `Error::LaneMemory`
    /// (upstream `fake.zig:79  memory_lanes`); None: unlimited.
    pub memory_lanes: Option<usize>,
    /// Prompt chunks a `prefill` call yields at when the stream's yield hook
    /// asks (upstream's `yield_check`).
    pub warm_images: bool,
    /// The last verify's rows, for test clocks (fake.zig:86 last_rows).
    pub last_rows: usize,
    /// The head gives its held chain back as alternatives (upstream
    /// `fake.zig:78  ranked`), so suffix-match grafts can read it.
    pub ranked: bool,
    /// Upstream target flags copied by wrappers (`backend.zig:84-94`).
    pub first_before_draft: bool,
    pub defer_lone_draft: bool,
    pub keep_full_lone: bool,
    pub penalties: bool,
    /// Whether the optional `features` slot stands (a recorder test turns it off).
    pub features_supported: bool,
    /// Optional `cancel_prefill` hook; Some means the slot stands.
    pub cancel_prefill_hook: Option<StreamResultHook<()>>,
    /// Optional `draft_capacity` hook; Some means the slot stands.
    pub draft_capacity_hook: Option<DraftCapacityHook>,
    /// Optional `held` hook; Some means the slot stands.
    pub held_drafts_hook: Option<HeldDraftsHook>,
    /// Optional `grow` hook; Some means the slot stands.
    pub grow_hook: Option<GrowHook>,
    /// Optional `draft` interception hook.
    pub draft_hook: Option<DraftHook>,
}

/// The optional `grow` slot's hook.
pub type GrowHook = Box<dyn for<'a> FnMut(Window<'a>) -> bool + Send>;

/// A test seam seeing each `draft` request list before the fake drafts
/// (upstream wrappers copy the vtable and intercept `draft`).
pub type DraftHook =
    Box<dyn for<'a, 's> FnMut(&[DraftRequest<'a, 's>]) -> Result<(), Error>>;

/// A verify-window hook type (see `Fake::verify_windows_hook`).
pub type VerifyWindowsHook = Box<dyn for<'a> FnMut(&[Window<'a>]) + Send>;

/// A ring slot: the draw it holds (None: free) and whether it still blocks a
/// queued draw.
#[derive(Clone, Copy, Default)]
struct RingSlot {
    handle: Option<u64>,
    blocking: bool,
}

impl Default for Fake {
    fn default() -> Fake {
        Fake {
            lanes: HashMap::new(),
            drawn: Vec::new(),
            rounds: 0,
            cycle_after: None,
            probe_prompt: 0,
            pattern: Vec::new(),
            answer_cycles: false,
            prefill_chunks: 0,
            prefill_count: 0,
            fail_pieces: 0,
            many_passes: 0,
            many_streams: 0,
            fail_runs: 0,
            runs: 0,
            begun_why: None,
            ring_len: None,
            ring: Vec::new(),
            ring_at: 0,
            fail_read: None,
            last_sampled: false,
            pieces_run: 0,
            joins: 0,
            head_accepts: None,
            drafts_calls: 0,
            drafts_most: 0,
            keep_calls: 0,
            full_keeps: 0,
            refuse_restores: false,
            refuse_restore_at: None,
            prefill_hook: None,
            reserve: None,
            prefill_stream_hook: None,
            fail_round: None,
            release_hook: None,
            verify_hook: None,
            verify_windows_hook: None,
            embedding_supported: false,
            readout_finish_supported: false,
            stepped_prefill: false,
            batched_prefill: false,
            batched_steps: false,
            piece_support: false,
            join_support: false,
            pieces_support: false,
            finals_support: false,
            chunk_invariant: true,
            reports_fill: true,
            refuse_sampled: false,
            score_hook: None,
            decide_hook: None,
            memory_lanes: None,
            warm_images: true,
            last_rows: 0,
            ranked: false,
            first_before_draft: false,
            defer_lone_draft: false,
            keep_full_lone: false,
            penalties: false,
            features_supported: true,
            cancel_prefill_hook: None,
            draft_capacity_hook: None,
            held_drafts_hook: None,
            grow_hook: None,
            draft_hook: None,
        }
    }
}

/// A test seam's view of one fake lane (upstream tests read
/// `fake.lanes.get(stream)` directly).
#[doc(hidden)]
pub struct LaneView<'a> {
    pub history: &'a [u32],
    pub base: usize,
    pub rows: &'a [u32],
    pub held: &'a [u32],
}

impl Fake {
    /// The live lanes' count (upstream's `target.lanes.count()` reads).
    pub fn lanes_count(&self) -> usize {
        self.lanes.len()
    }

    /// Verify rounds the fake ran (upstream tests read `target.rounds`
    /// directly; the Rust field is private, so this is the test accessor).
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// A test seam appending one token to a stream's fake lane history
    /// (upstream tests write `target.lanes.getPtr(s).?.history.append(...)`).
    #[doc(hidden)]
    pub fn lane_push_for_test(&mut self, s: *const Stream<'_>, token: u32) -> bool {
        match self.lanes.get_mut(&(s as usize)) {
            Some(l) => {
                l.history.push(token);
                true
            }
            None => false,
        }
    }

    /// A test seam reading a stream's fake lane (upstream tests reach
    /// `f.lanes.get(stream)` for its history, base, rows and held drafts).
    #[doc(hidden)]
    pub fn lane_for_test(&self, s: *const Stream<'_>) -> Option<LaneView<'_>> {
        self.lanes
            .get(&(s as usize))
            .map(|l| LaneView {
                history: &l.history,
                base: l.base,
                rows: &l.rows,
                held: &l.held,
            })
    }

    pub fn new() -> Fake {
        Fake {
            pattern: vec![11, 12, 13],
            ..Fake::default()
        }
    }

    /// The same target filling its prompt a chunk a call (`prefill_chunks`), as
    /// a backend with `prefill_step`. Upstream: `fake.zig:140  pub fn stepped`.
    pub fn stepped(&mut self) -> &mut Fake {
        self.stepped_prefill = true;
        self
    }

    /// The same target taking several prompts in one pass (`prefill_many`).
    pub fn batched(&mut self) -> &mut Fake {
        self.batched_prefill = true;
        self
    }

    /// `batched` beside `stepped` with `many_rows = 8`.
    pub fn batched_steps(&mut self) -> &mut Fake {
        self.stepped_prefill = true;
        self.batched_prefill = true;
        self.batched_steps = true;
        self
    }

    /// The backend with prompts in pieces (begin / piece / finish).
    pub fn piece_backend(&mut self) -> &mut Fake {
        self.piece_support = true;
        self
    }

    /// `piece_backend` whose prompts may leave their last token to the first
    /// round (Config.join_tail).
    pub fn join_backend(&mut self) -> &mut Fake {
        self.piece_support = true;
        self.join_support = true;
        self
    }

    /// `join_backend` that takes a round's pieces in one call.
    pub fn run_backend(&mut self) -> &mut Fake {
        self.piece_support = true;
        self.join_support = true;
        self.pieces_support = true;
        self
    }

    /// The queued draws the ring still holds unread.
    pub fn ring_held(&self) -> usize {
        self.ring.iter().filter(|slot| slot.blocking).count()
    }

    /// The kept state's tokens, which stand in for the prompt's first `at`,
    /// into an empty history (fake.zig:352 `seed`).
    fn seed_history(&mut self, s: *mut Stream<'_>, stream: &mut Stream<'_>) -> Result<(), Error> {
        if stream.reuse.saved.is_null() {
            return Ok(());
        }
        if stream.memory_active {
            // A folded-memory snapshot belongs to the controller; this fake
            // cannot restore it and refuses the fallback before a placeholder
            // row is fed as text (memory_restore.zig:5).
            stream.reuse_failed = true;
            stream.reuse_error = Some(crate::prompt_cache::StoreError::RestoreRejected);
            return crate::memory_restore::refuse_fallback(stream)
                .map_err(|_| Error::MemoryRestoreFailed);
        }
        let refuse = self.refuse_restores || self.refuse_restore_at == Some(stream.reuse.at);
        let Lane { history, restored, .. } = self.lanes.entry(s as usize).or_default();
        if !history.is_empty() {
            return Ok(());
        }
        if refuse {
            stream.reuse_failed = true;
            stream.reuse_error = Some(crate::prompt_cache::StoreError::RestoreRejected);
        } else {
            // The kept state's tokens stand in for the prompt's first `at`.
            // Safety: the saved pointer is this fake's own save_for_test product.
            let kept: &mut Vec<u32> = unsafe { &mut *(stream.reuse.saved as *mut Vec<u32>) };
            history.extend_from_slice(kept);
            *restored = stream.reuse.at;
        }
        Ok(())
    }

    /// The prompt's tokens into the lane's history up to `to`, a mark's hook at
    /// each one passed (fake.zig:365 `grow`).
    fn grow_history(
        &mut self,
        s: *mut Stream<'_>,
        stream: &mut Stream<'_>,
        to: usize,
    ) -> Result<(), Error> {
        let Lane { history, .. } = self.lanes.entry(s as usize).or_default();
        if to <= history.len() {
            return Ok(());
        }
        let marks = stream.reuse.marks;
        let has_hook = stream.reuse.hook.is_some();
        let prompt_len = stream.prompt().len();
        let end = to.min(prompt_len);
        if history.len() >= end {
            return Ok(());
        }
        // The prompt's unread tail, collected so the mark hook can borrow the
        // stream while the history holds its own borrow of the fake's lanes.
        let tail: Vec<u32> = stream.prompt()[history.len()..end].to_vec();
        let mut at = history.len();
        for t in tail {
            at += 1;
            history.push(t);
            if marks.contains(&(at as u32)) && has_hook {
                if let Some(hook) = &mut stream.reuse.hook {
                    // Safety: the mark hook re-enters the host with this stream.
                    hook.at(s, at as u32);
                }
            }
        }
        Ok(())
    }

    /// The pass's end: the cache holds the prompt, from a kept state where one
    /// was restored (fake.zig's `fillPrompt`).
    fn fill_history(&mut self, s: *mut Stream<'_>, stream: &mut Stream<'_>) -> Result<(), Error> {
        stream.cached = 0;
        self.seed_history(s, stream)?;
        stream.cached = self.lanes.get(&(s as usize)).map_or(0, |l| l.restored);
        let len = stream.prompt().len();
        self.grow_history(s, stream, len)
    }

    /// Draw a token at `position`, taking a ring slot when the backend has one.
    fn draw(&mut self, s: *mut Stream<'_>, position: u64, blocking: bool) -> Result<u64, Error> {
        // Safety: the stream pointer.
        let sampling = unsafe { (*s).sampling };
        let Fake {
            lanes,
            drawn,
            cycle_after,
            probe_prompt,
            pattern,
            answer_cycles,
            ..
        } = self;
        let lane = lanes.entry(s as usize).or_default();
        if position != lane.history.len() as u64 {
            return Err(Error::PositionMismatch);
        }
        let token = target_next(
            *cycle_after,
            *probe_prompt,
            pattern,
            *answer_cycles,
            &lane.history,
            sampling,
            position,
        );
        drawn.push(token);
        let handle = drawn.len() as u64 - 1;
        let len = self.ring_len;
        if let Some(len) = len {
            if self.ring.len() != len {
                self.ring.resize(len, RingSlot::default());
            }
            let at = self.ring_at;
            if blocking && self.ring[at].blocking {
                return Err(Error::Backend("HandleOutOfStep".into()));
            }
            self.ring[at] = RingSlot {
                handle: Some(handle),
                blocking,
            };
            self.ring_at = (self.ring_at + 1) % len;
        }
        Ok(handle)
    }

    fn ring_free(&mut self, handle: u64) {
        for slot in &mut self.ring {
            if slot.handle == Some(handle) {
                *slot = RingSlot::default();
                return;
            }
        }
    }

    /// Upstream: `save` (fake.zig:157) — a copy of the stream's cache at `at`
    /// tokens (the prompt pass stands there), for core/prompt_cache.zig.
    ///
    /// # Safety
    ///
    /// `s` per the crate's invariants; the caller frees the result with
    /// `drop_saved`.
    pub unsafe fn save_for_test(&mut self, s: *mut Stream<'_>, at: u32) -> Result<*mut Vec<u32>, Error> {
        let lane = self.lanes.get_mut(&(s as usize)).ok_or(Error::NotAtMark)?;
        if lane.history.len() != at as usize {
            return Err(Error::NotAtMark);
        }
        Ok(Box::into_raw(Box::new(lane.history.clone())))
    }

    /// Upstream: `drop` (fake.zig:164).
    ///
    /// # Safety
    ///
    /// `saved` is a pointer `save_for_test` made and nothing else freed.
    pub unsafe fn drop_saved(&mut self, saved: *mut Vec<u32>) {
        drop(unsafe { Box::from_raw(saved) });
    }
}

impl Backend for Fake {
    fn first_before_draft(&self) -> bool {
        self.first_before_draft
    }

    fn defer_lone_draft(&self) -> bool {
        self.defer_lone_draft
    }

    fn keep_full_lone(&self) -> bool {
        self.keep_full_lone
    }

    fn penalties(&self) -> bool {
        self.penalties
    }

    fn warm_images(&self) -> bool {
        self.warm_images
    }

    fn has_prefill_many(&self) -> bool {
        self.batched_prefill
    }

    fn many_rows(&self) -> u32 {
        if self.batched_steps { 8 } else { 0 }
    }

    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        if !self.batched_prefill {
            return Ok(false);
        }
        if let Some(n) = self.memory_lanes {
            if self.lanes.len() + ss.len() > n {
                return Ok(false); // not all at once: one at a time instead
            }
        }
        for (i, &s) in ss.iter().enumerate() {
            if let Err(err) = self.prefill(s) {
                // none left prefilled, as the contract says
                for &done in &ss[..=i] {
                    self.lanes.remove(&(done as usize));
                }
                return Err(err);
            }
        }
        self.many_passes += 1;
        self.many_streams += ss.len();
        Ok(true)
    }

    fn has_grow(&self) -> bool {
        self.grow_hook.is_some()
    }

    fn grow(&mut self, w: Window<'_>) -> bool {
        match &mut self.grow_hook {
            Some(hook) => hook(w),
            None => true,
        }
    }

    fn has_pieces(&self) -> bool {
        self.piece_support
    }

    fn has_join(&self) -> bool {
        self.join_support
    }

    fn has_pieces_run(&self) -> bool {
        self.pieces_support
    }

    fn has_finals(&self) -> bool {
        self.finals_support
    }

    fn begin(&mut self, s: *mut Stream<'_>) -> Result<Begun, Error> {
        let lane = self.lanes.entry(s as usize).or_default();
        *lane = Lane::default();
        Ok(Begun {
            cached: 0,
            damaged: false,
            why: self.begun_why,
        })
    }

    fn piece(
        &mut self,
        s: *mut Stream<'_>,
        start: u64,
        end: u64,
        _save: bool,
    ) -> Result<(), Error> {
        if self.fail_pieces > 0 {
            self.fail_pieces -= 1;
            return Err(Error::Backend("Unbound".into()));
        }
        // Safety: the stream pointer, live for the piece.
        let prompt_len = unsafe { (*s).prompt_len } as u64;
        // Safety: prompt() borrows the stream's context.
        let tokens: Vec<u32> = unsafe {
            let stream = &*s;
            stream.prompt()[start as usize..end as usize].to_vec()
        };
        let lane = self.lanes.entry(s as usize).or_default();
        if lane.history.len() as u64 != start || end + 1 > prompt_len {
            return Err(Error::PositionMismatch);
        }
        lane.history.extend_from_slice(&tokens);
        self.pieces_run += 1;
        Ok(())
    }

    fn finish(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        // Safety: the stream pointer.
        let last = unsafe {
            let x = &*s;
            (x.prompt_len, x.prompt()[x.prompt_len - 1])
        };
        let lane = self.lanes.entry(s as usize).or_default();
        if lane.history.len() + 1 != last.0 {
            return Err(Error::PositionMismatch);
        }
        lane.history.push(last.1);
        Ok(())
    }

    fn join(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        // Safety: the stream pointer.
        let prompt_len = unsafe { (*s).prompt_len };
        let len = self.lanes.get(&(s as usize)).map_or(0, |l| l.history.len());
        if len + 1 != prompt_len {
            return Err(Error::PositionMismatch);
        }
        self.joins += 1;
        Ok(true)
    }

    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        if self.fail_runs > 0 {
            self.fail_runs -= 1;
            return Err(Error::Backend("Unbound".into()));
        }
        self.runs += 1;
        for p in list {
            self.piece(p.stream, p.start, p.end, p.save)?;
        }
        Ok(())
    }

    fn has_features(&self) -> bool {
        self.features_supported
    }

    fn has_cancel_prefill(&self) -> bool {
        self.cancel_prefill_hook.is_some()
    }

    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        match &mut self.cancel_prefill_hook {
            Some(hook) => hook(s),
            None => Ok(()),
        }
    }

    fn has_draft_capacity(&self) -> bool {
        self.draft_capacity_hook.is_some()
    }

    fn draft_capacity(&mut self, s: *mut Stream<'_>) -> u32 {
        match &mut self.draft_capacity_hook {
            Some(hook) => hook(s),
            None => 0,
        }
    }

    fn has_held(&self) -> bool {
        // Upstream's fake vtable always carries `held` (`fake.zig:116`); a
        // test hook overrides the readback, it does not stand for its presence.
        true
    }

    /// Upstream: `fake.zig:422  fn heldDrafts` — the stream's held drafts
    /// (the grammar window's read); a test hook overrides it when set.
    fn held_drafts(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        if let Some(hook) = &mut self.held_drafts_hook {
            return hook(s, out);
        }
        let held = self.lanes.entry(s as usize).or_default().held.clone();
        let want: usize = out.iter().map(|x| x.len()).sum();
        if want > held.len() {
            return Err(Error::Backend("NotHeld".into()));
        }
        let mut at = 0usize;
        for slice in out.iter_mut() {
            let n = slice.len();
            slice.copy_from_slice(&held[at..at + n]);
            at += n;
        }
        Ok(true)
    }

    fn has_first_row(&self) -> bool {
        true
    }

    fn has_first_masked(&self) -> bool {
        true
    }

    /// Upstream: `prefill` (fake.zig:141).
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        // Safety: the stream pointer, reborrowed after test hooks that may
        // re-enter the host with it.
        if self.refuse_sampled && unsafe { (*s).sampling.is_some() } {
            return Err(Error::Backend("sampling refused".into()));
        }
        if let Some(n) = self.memory_lanes
            && !self.lanes.contains_key(&(s as usize))
            && self.lanes.len() >= n
        {
            return Err(Error::LaneMemory);
        }
        if !self.lanes.contains_key(&(s as usize))
            && let Some(r) = &mut self.reserve
        {
            (r.take)(s)?;
        }
        self.lanes.insert(s as usize, Lane::default());
        let chunks = if self.prefill_chunks == 0 { 1 } else { self.prefill_chunks };
        for chunk in 0..chunks {
            self.prefill_count += 1;
            unsafe {
                (*s).fill_at.store(
                    ((*s).prompt_len as u64 * (chunk as u64 + 1) / chunks as u64) as u32,
                    Ordering::Relaxed,
                );
            }
            if let Some(hook) = &mut self.prefill_hook {
                hook(chunk);
            }
            if let Some(hook) = &mut self.prefill_stream_hook {
                hook(s, chunk);
            }
            // Safety: the stream pointer.
            let cancelled = unsafe { (*s).is_cancelled() };
            if cancelled {
                return Err(Error::Cancelled);
            }
            // Safety: the stream pointer.
            let yielded = unsafe { (*s).yields() };
            if yielded {
                return Err(Error::Yielded);
            }
        }
        // Safety: the stream pointer.
        let stream = unsafe { &mut *s };
        self.fill_history(s, stream)
    }

    /// One prompt chunk a call (`prefill_chunks`), as upstream's
    /// `prefillStep` (fake.zig:304): `Some(true)` while rows remain,
    /// `Some(false)` when the pass is done.
    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        if !self.stepped_prefill {
            return Ok(None);
        }
        // Safety: the stream pointer.
        let stream = unsafe { &mut *s };
        if self.refuse_sampled && stream.sampling.is_some() {
            return Err(Error::Backend("sampling refused".into()));
        }
        if let Some(n) = self.memory_lanes
            && !self.lanes.contains_key(&(s as usize))
            && self.lanes.len() >= n
        {
            return Err(Error::LaneMemory);
        }
        if !self.lanes.contains_key(&(s as usize))
            && let Some(r) = &mut self.reserve
        {
            (r.take)(s)?;
        }
        let filled = {
            let lane = self.lanes.entry(s as usize).or_default();
            if !lane.filling {
                *lane = Lane {
                    filling: true,
                    ..Lane::default()
                };
            }
            lane.filled
        };
        // The pass's chunk count: the configured one, more when the caller caps
        // each chunk's rows (fake.zig:334  fn chunksFor).
        let configured = self.prefill_chunks.max(1);
        let chunks = if max_rows == 0 {
            configured
        } else {
            configured.max(
                ((stream.prompt_len as u64 + u64::from(max_rows) - 1) / u64::from(max_rows))
                    .max(1) as usize,
            )
        };
        self.prefill_count += 1;
        if let Some(hook) = &mut self.prefill_hook {
            hook(filled);
        }
        if let Some(hook) = &mut self.prefill_stream_hook {
            hook(s, filled);
        }
        let stream = unsafe { &mut *s };
        if stream.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let (done, at) = {
            let lane = self.lanes.entry(s as usize).or_default();
            lane.filled += 1;
            let at = (stream.prompt_len as u64 * lane.filled as u64 / chunks as u64)
                .min(stream.prompt_len as u64);
            stream.fill_at.store(at as u32, Ordering::Relaxed);
            (lane.filled >= chunks, at)
        };
        // The kept rows stand from the first step, and each chunk's rows grow
        // the history (fake.zig:319-320) as the wrapper asks features.
        self.seed_history(s, stream)?;
        self.grow_history(s, stream, at as usize)?;
        if !done {
            return Ok(Some(true));
        }
        self.lanes.entry(s as usize).or_default().filling = false;
        self.fill_history(s, stream)?;
        Ok(Some(false))
    }

    fn has_fill_step(&self) -> bool {
        self.stepped_prefill
    }

    fn reports_fill(&self) -> bool {
        self.reports_fill
    }

    fn chunk_invariant(&self) -> bool {
        self.chunk_invariant
    }

    /// Upstream: `first` (fake.zig:170).
    ///
    /// Safety: `s` per the crate invariants.
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.draw(s, position, false)
    }

    /// The first token drawn under a mask: the fake's own draw when the
    /// grammar allows it, else the next allowed token
    /// (upstream's `firstMasked`).
    ///
    /// Safety: `s` per the crate invariants.
    fn first_masked(&mut self, s: *mut Stream<'_>, position: u64, mask: &[u32]) -> Result<u64, Error> {
        let handle = self.first(s, position)?;
        let at = handle as usize;
        self.drawn[at] = allowed(self.drawn[at], mask)?;
        Ok(handle)
    }

    /// Upstream: `firstRow` (fake.zig:174).
    ///
    /// Safety: `s` per the crate invariants.
    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<LogprobRow, Error> {
        // Safety: the stream pointer.
        unsafe {
            let stream = &*s;
            let Fake {
                lanes,
                cycle_after,
                probe_prompt,
                pattern,
                answer_cycles,
                ..
            } = self;
            let lane = lanes.get(&(s as usize)).ok_or(Error::PositionMismatch)?;
            let pick = target_next(
                *cycle_after,
                *probe_prompt,
                pattern,
                *answer_cycles,
                &lane.history,
                stream.sampling,
                lane.history.len() as u64,
            );
            Ok(row_at(&lane.history, pick, stream.logprobs.unwrap()))
        }
    }

    /// Upstream: `queue` (fake.zig:179).
    ///
    /// Safety: `s` per the crate invariants.
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        let value = self.value(feed);
        self.lanes.entry(s as usize).or_default().history.push(value);
        self.draw(s, position, true)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.ring_free(handle);
        if self.fail_read == Some(handle) {
            return Err(Error::Backend("GpuFailed".into()));
        }
        self.drawn
            .get(handle as usize)
            .copied()
            .ok_or(Error::PositionMismatch)
    }

    /// Upstream: `verify` (fake.zig:176) — each row reads the cache and its own
    /// path from the pending row.
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        if let Some(hook) = &mut self.verify_hook {
            hook(windows.len());
        }
        if let Some(hook) = &mut self.verify_windows_hook {
            hook(windows);
        }
        self.rounds += 1;
        if self.fail_round == Some(self.rounds) {
            return Err(Error::Backend("GpuFailed".into()));
        }
        self.last_rows = 0;
        self.last_sampled = false;
        for (w, o) in windows.iter().zip(out.iter_mut()) {
            self.last_rows += w.rows();
            // Safety: the window's stream pointer.
            self.last_sampled |= unsafe { (*w.stream).sampling.is_some() };
            // Safety: the window's stream pointer.
            let (sampling, logprobs) = unsafe { ((*w.stream).sampling, (*w.stream).logprobs) };
            let Fake {
                lanes,
                cycle_after,
                probe_prompt,
                pattern,
                answer_cycles,
                ..
            } = self;
            let lane = lanes.entry(w.stream as usize).or_default();
            lane.base = lane.history.len();
            lane.rows.clear();
            lane.rows.push(w.pending);
            lane.rows.extend_from_slice(&lane.held[..w.held as usize]);
            lane.rows.extend_from_slice(w.tokens);
            o.drafts.copy_from_slice(&lane.rows[1..]);
            let parents: Vec<i32> = match w.parents {
                Some(ps) => ps.to_vec(),
                None => accept::row_parents(lane.rows.len(), None),
            };
            let mut sampled: Vec<u32> = Vec::with_capacity(lane.rows.len());
            let mut rows: Vec<LogprobRow> = Vec::new();
            for r in 0..lane.rows.len() {
                // Each row reads the cache and its own path from the pending row.
                lane.history.truncate(lane.base);
                let mut path: Vec<u32> = Vec::new();
                let mut at: i32 = r as i32;
                while at >= 0 {
                    path.insert(0, lane.rows[at as usize]);
                    at = parents[at as usize];
                }
                lane.history.extend_from_slice(&path);
                if w.positions[r] != lane.history.len() as u64 {
                    return Err(Error::PositionMismatch);
                }
                let mut token = target_next(
                    *cycle_after,
                    *probe_prompt,
                    pattern,
                    *answer_cycles,
                    &lane.history,
                    sampling,
                    w.positions[r],
                );
                if !w.masks.is_empty() {
                    // The row's grammar bits (fake.zig:478).
                    let words = w.masks.len() / lane.rows.len();
                    token = allowed(token, &w.masks[r * words..][..words])?;
                }
                sampled.push(token);
                if !o.rows.is_empty() {
                    rows.push(row_at(&lane.history, token, logprobs.unwrap()));
                }
            }
            o.sampled.copy_from_slice(&sampled);
            if !o.rows.is_empty() {
                o.rows.copy_from_slice(&rows);
            }
            lane.history.truncate(lane.base);
            // A chain keeps every row unless rolled back.
            lane.history.extend_from_slice(&lane.rows);
        }
        Ok(())
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.keep_calls += 1;
        for (w, path) in windows.iter().zip(paths.iter()) {
            if path.len() == w.rows() {
                self.full_keeps += 1;
            }
            let lane = self
                .lanes
                .get_mut(&(w.stream as usize))
                .ok_or(Error::PositionMismatch)?;
            lane.history.truncate(lane.base);
            for &r in path.iter() {
                lane.history.push(lane.rows[r as usize]);
            }
        }
        Ok(())
    }

    /// Upstream: `draft` (fake.zig:213) — the head reads the last verify's kept
    /// rows (a shared round drafts before its rollback).
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        if let Some(hook) = &mut self.draft_hook {
            hook(requests)?;
        }
        self.drafts_calls += 1;
        self.drafts_most = self.drafts_most.max(requests.len());
        for r in requests {
            // Safety: the stream pointer.
            let sampling = unsafe { (*r.stream).sampling };
            let value = self.value(r.first.unwrap_or(Feed::Value(0)));
            let first_pending = match r.first {
                Some(feed) => self.value(feed),
                None => r.follow[r.follow.len() - 1],
            };
            let Fake {
                lanes,
                cycle_after,
                probe_prompt,
                pattern,
                answer_cycles,
                head_accepts,
                ..
            } = self;
            let lane = lanes.entry(r.stream as usize).or_default();
            let mut guess: Vec<u32> = Vec::new();
            match r.rows {
                Some(path) => {
                    guess.extend_from_slice(&lane.history[..lane.base]);
                    for &row in path {
                        guess.push(lane.rows[row as usize]);
                    }
                }
                None => guess.extend_from_slice(&lane.history),
            }
            if r.position != guess.len() as u64 + 1 {
                return Err(Error::PositionMismatch);
            }
            lane.held.clear();
            guess.push(first_pending);
            for j in 0..r.depth {
                let at = r.position + j as u64;
                let mut t = target_next(
                    *cycle_after,
                    *probe_prompt,
                    pattern,
                    *answer_cycles,
                    &guess,
                    sampling,
                    at,
                );
                let wrong = match *head_accepts {
                    Some(k) => j as usize == k,
                    None => {
                        (at.wrapping_mul(2654435761).wrapping_add(j as u64) % 5) == 0
                    }
                };
                if wrong {
                    t = (t + 1) % VOCAB; // a wrong guess now and then
                }
                lane.held.push(t);
                guess.push(t);
            }
            let _ = value;
        }
        Ok(())
    }

    /// A row's "state" is its token (one u32 a row, whatever the taps): enough for
    /// a drafter to rebuild the history. Upstream: `features` (fake.zig:243).
    fn features(
        &mut self,
        s: *mut Stream<'_>,
        _taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        let lane = self
            .lanes
            .get(&(s as usize))
            .ok_or(Error::PositionMismatch)?;
        if start + count as u64 > lane.history.len() as u64 {
            return Err(Error::RowsNotHeld);
        }
        Ok(Features {
            space: Space::Host,
            dtype: Dtype::U32,
            buffer: lane.history.as_ptr() as u64,
            offset: start * 4,
            rows: count,
            row_bytes: 4,
            device: 0,
            ready: None,
            normalized: None,
        })
    }

    fn has_alternatives(&self) -> bool {
        true
    }

    /// Upstream: `fake.zig:413  fn alternatives`.
    fn alternatives(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [crate::backend::Alternative],
    ) -> Result<usize, Error> {
        if !self.ranked {
            return Ok(0);
        }
        let held = self
            .lanes
            .get(&(s as usize))
            .map_or(&[][..], |lane| lane.held.as_slice());
        let n = out.len().min(held.len());
        for (o, &t) in out[..n].iter_mut().zip(held[..n].iter()) {
            o.tokens = [
                t,
                (t + 1) % VOCAB,
                (t + 2) % VOCAB,
                (t + 3) % VOCAB,
            ];
            o.probs = [0.5, 0.2, 0.1, 0.1];
        }
        Ok(n)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        if self.lanes.remove(&(s as usize)).is_some()
            && let Some(r) = &mut self.reserve
        {
            (r.give)(s);
        }
        if let Some(hook) = &mut self.release_hook {
            hook();
        }
    }

    fn has_embedding(&self) -> bool {
        self.embedding_supported
    }

    fn has_readout_finish(&self) -> bool {
        self.readout_finish_supported
    }

    fn score(
        &mut self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, Error> {
        let hook = self
            .score_hook
            .as_mut()
            .ok_or_else(|| Error::Backend("this backend does not score".into()))?;
        hook(prompt, labels, logits, mass)
    }

    fn decide(
        &mut self,
        trunk: &[u32],
        branches: &[&[u32]],
        counts: &[usize],
        labels: &[u32],
        logits: &mut [f64],
    ) -> Result<(), DecideError> {
        let hook = self
            .decide_hook
            .as_mut()
            .ok_or_else(|| DecideError::Failed("this backend does not decide".into()))?;
        hook(trunk, branches, counts, labels, logits)
    }

    fn has_score(&self) -> bool {
        self.score_hook.is_some()
    }

    fn has_decide(&self) -> bool {
        self.decide_hook.is_some()
    }
}

impl Fake {
    fn value(&self, feed: Feed) -> u32 {
        match feed {
            Feed::Handle(h) => self.drawn[h as usize],
            Feed::Value(v) => v,
        }
    }
}
