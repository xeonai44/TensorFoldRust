//! What the round loop asks a backend (Metal, CUDA or the fake) to compute; drawn
//! tokens stay on the GPU behind handles.
//!
//! Port of `zig/src/core/lanes/backend.zig`. The vtable becomes a trait: required
//! slots stay required, the optional ones become default methods that refuse, so a
//! backend grows into them exactly the way upstream's null vtable slots do.

use crate::Error;
use crate::shape::Shape;
use crate::stream::{Held, Stream};
use tensorfold_engine::LogprobRow;

/// Why a packed decision did not complete: a client refusal with its reason,
/// or an engine failure with its message. Upstream: `error.Refused` plus the
/// caller's `problem` out-parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecideError {
    Refused(String),
    Failed(String),
}

/// A token to feed: one the backend drew and holds (a handle), or a host value
/// (forced or pending). Upstream: `backend.zig:9  pub const Feed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    Handle(u64),
    Value(u32),
}

/// One stream's verify window: its pending row, then its drafts, each row drawn at
/// its own keyed position. Upstream: `backend.zig:12  pub const Window`.
///
/// Safety: `stream` points at a live, boxed stream under the crate's invariants
/// (lib.rs); the backend reads it, never frees it.
#[derive(Clone, Copy)]
pub struct Window<'a> {
    pub stream: *mut Stream<'a>,
    pub pending: u32,
    /// Rows after the pending one taken from the drafts the backend holds for the
    /// stream.
    pub held: u32,
    /// Drafts known on the host (forced, copied, tree); empty when held > 0.
    pub tokens: &'a [u32],
    /// Each row's parent row (row 0: -1) for a tree; None for a chain.
    pub parents: Option<&'a [i32]>,
    /// The absolute position each row's draw is keyed at.
    pub positions: &'a [u64],
    /// Also draft each row's first head draft behind the verify (speculate_early).
    pub early: bool,
    /// Each row's allowed-token bits (rows x words, `grammar.zig`); empty:
    /// none (backend.zig:20).
    pub masks: &'a [u32],
}

impl Window<'_> {
    /// Upstream: `rows` — 1 + held + tokens.
    pub fn rows(&self) -> usize {
        1 + self.held as usize + self.tokens.len()
    }
}

/// A drafted level's best tokens by the head (the first is the held draft) and the
/// head's probability for each. Upstream: `backend.zig:27  Alternative`.
#[derive(Clone, Copy)]
pub struct Alternative {
    pub tokens: [u32; 4],
    pub probs: [f64; 4],
}

/// A window's results: each row's drawn token, the held drafts the forward verified,
/// and logprob rows when asked. Upstream: `backend.zig:30  Verified`.
pub struct Verified<'a> {
    pub sampled: &'a mut [u32],
    pub drafts: &'a mut [u32],
    pub rows: &'a mut [LogprobRow],
}

/// A short-lived normalized row view; keep its bytes valid until reads are queued
/// on the same ordered stream. Upstream: `backend.zig:38  Features.Normalized`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Normalized {
    pub buffer: u64,
    pub byte_offset: u64,
    pub start: u64,
    pub rows: u32,
    pub row_bytes: u32,
}

/// Tapped cache rows for a drafter: the prompt's until the first verify, then each
/// verify's kept rows until the next. Upstream: `backend.zig:33  Features`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub space: Space,
    pub dtype: Dtype,
    /// A host pointer, or a device pointer on `device`.
    pub buffer: u64,
    /// Bytes into `buffer` where the first row starts.
    pub offset: u64,
    /// Packed rows, row-major.
    pub rows: u32,
    /// A row is the drafter's taps in its order, each the hidden width of dtype.
    pub row_bytes: u32,
    /// The drafter must run on this device.
    pub device: i32,
    /// The fence to wait on before reading (None: written).
    pub ready: Option<u64>,
    /// Optional already-normalized view of some or all rows in this request.
    pub normalized: Option<Normalized>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Host,
    Device,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    U32,
}

impl Dtype {
    /// Upstream's `@tagName(l.dtype)` (the recorder summary's word).
    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bf16 => "bf16",
            Dtype::F16 => "f16",
            Dtype::F32 => "f32",
            Dtype::U32 => "u32",
        }
    }
}

/// Takes a prompt chunk's tapped rows, the first at position `start`, while they
/// are still held. Upstream: `backend.zig:58  FeatureSink`.
///
/// Safety: every `*mut Stream` passed to [`FeatureSink::take`] is a live stream
/// under the crate's invariants (lib.rs), as for the `Backend` vtable.
pub struct FeatureSink<'a> {
    take_fn: &'a mut dyn FnMut(*mut Stream<'_>, Features, u64) -> Result<(), Error>,
}

impl<'a> FeatureSink<'a> {
    /// Wrap a host closure as a feature sink. Upstream constructs the
    /// `{ .ptr, .take }` pair directly at each call site.
    pub fn new(
        take: &'a mut dyn FnMut(*mut Stream<'_>, Features, u64) -> Result<(), Error>,
    ) -> Self {
        FeatureSink { take_fn: take }
    }

    /// Give the sink `s`'s rows `[start, start + f.rows)`. Upstream:
    /// `FeatureSink.take`.
    ///
    /// # Errors
    /// The sink's refusal.
    pub fn take(&mut self, s: *mut Stream<'_>, f: Features, start: u64) -> Result<(), Error> {
        (self.take_fn)(s, f, start)
    }
}

/// Absorb a stream's kept rows into its draft head and hold `depth` drafts for its
/// next round. Upstream: `backend.zig:48  DraftRequest`.
///
/// Safety: `stream` per the crate invariants; `lanes`, when set, points at a Shape
/// the caller keeps alive until the next `draft`.
#[derive(Clone, Copy)]
pub struct DraftRequest<'a, 's> {
    pub stream: *mut Stream<'s>,
    /// The token after each kept row (the last is the stream's pending token).
    pub follow: &'a [u32],
    /// The prompt's first token when it is still on the device (follow is then
    /// empty).
    pub first: Option<Feed>,
    /// The kept rows of the last verify; None: the prompt's last row.
    pub rows: Option<&'a [u32]>,
    /// The cache length the last verify started from.
    pub start: u64,
    /// Where the first draft lands (the new cache length + 1).
    pub position: u64,
    /// Drafts to hold (0: absorb only).
    pub depth: u32,
    /// Settle the drafts the verify began (speculate_early) instead of drafting
    /// late.
    pub early: bool,
    /// A tree of drafts to hold, each lane its parent's rank-r head token (depth
    /// unused).
    pub lanes: Option<&'a Shape>,
    /// Also keep each chained level's best tokens (alternatives(), for grafts).
    pub ranks: bool,
    /// The proposal plan this request is routed to (None until the service
    /// chooses one) (backend.zig:74). A pointer, as upstream keeps it: the
    /// plan belongs to the service, which outlives this request.
    pub plan: Option<*const crate::proposal_head::Plan<'a>>,
}

impl<'a, 's> DraftRequest<'a, 's> {
    /// Upstream's field defaults (backend.zig:48).
    pub fn new(
        stream: *mut Stream<'s>,
        follow: &'a [u32],
        start: u64,
        position: u64,
        depth: u32,
    ) -> Self {
        DraftRequest {
            stream,
            follow,
            first: None,
            rows: None,
            start,
            position,
            depth,
            early: false,
            lanes: None,
            ranks: false,
            plan: None,
        }
    }
}

/// Free and total page counts in a paged KV pool for preemption decisions.
/// Upstream: `backend.zig:98  pub const PoolStats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub free_pages: u32,
    pub total_pages: u32,
}

/// An opaque evicted lane snapshot paired with its SHA-256 content digest and
/// page count. Upstream: `backend.zig:101  pub const SwapHandle`.
///
/// Safety: `ptr` is a handle the backend that produced it owns until
/// `restore_lane` consumes it or `drop_swap` frees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapHandle {
    pub ptr: usize,
    pub digest: [u8; 32],
    pub pages: u32,
}

/// One stream's prompt rows `[start, end)` of a round (`save`: the prompt's
/// snapshot right after them). Upstream: `backend.zig:193  pub const Piece`.
pub struct Piece<'a> {
    pub stream: *mut Stream<'a>,
    pub start: u64,
    pub end: u64,
    pub save: bool,
}

/// `begin`'s outcome: restored prefix tokens, damaged (saved entry failed),
/// `why` its miss account. Upstream: `backend.zig:196  pub const Begun`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Begun {
    pub cached: u64,
    pub damaged: bool,
    pub why: Option<tensorfold_core::why::Why>,
}

/// What the round loop asks a backend to compute. Upstream: `backend.zig:61
/// pub const Backend` — the vtable.
///
/// Safety: every `*mut Stream` the loop hands a backend is a live, boxed stream
/// under the crate's invariants; backends may read and mutate them and must not
/// free them.
pub trait Backend {
    /// Prefill the stream's prompt into its caches (and its draft head's).
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error>;
    /// Draw the first token from the prompt's last row at `position`; a handle to
    /// it.
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error>;
    /// Feed one token and queue the draw of the next at `position` (a one-token
    /// round); a handle to it.
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error>;

    /// Draw the first token under a grammar mask (bit t % 32 of word t / 32
    /// allows token t), from the prompt's last row at `position`; a handle to
    /// it (optional). Upstream: `first_masked`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        _mask: &[u32],
    ) -> Result<u64, Error> {
        self.first(s, position)
    }
    /// The value of a drawn token (waits for the GPU).
    fn read(&mut self, handle: u64) -> Result<u32, Error>;
    /// One forward over every window, each row drawn with its stream's sampling at
    /// its position.
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error>;
    /// Roll each stream's caches back to its kept rows (a prefix count, or a tree's
    /// path).
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error>;
    /// Absorb kept rows and hold drafts for the next round (one batch for a shared
    /// round).
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error>;

    /// Run the routed proposal head (optional). Upstream: optional
    /// `proposal_draft`.
    fn proposal_draft(&mut self, _requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        Err(Error::Backend("the backend has no proposal head".into()))
    }

    /// Clear a stream's proposals (optional). Upstream: optional
    /// `clear_proposals`.
    fn clear_proposals(&mut self, _s: *mut Stream<'_>) {}

    /// The proposal routing service this backend carries, when any
    /// (upstream's `Backend.proposal_head`). The copy is the service's
    /// pointer, as upstream keeps it.
    fn proposal_head(&self) -> Option<crate::proposal_head::Service<'static>> {
        None
    }

    /// Whether the proposal head routes requests (its mode is not legacy)
    /// (backend.zig:229 `proposals`).
    fn proposals(&self) -> bool {
        self.proposal_head()
            .is_some_and(|s| s.mode != crate::proposal_head::Mode::Legacy)
    }

    /// Route drafts through the proposal head when the backend carries one,
    /// else the legacy callback (backend.zig:237 `draftIn`).
    ///
    /// # Errors
    /// The backend's or proposal head's refusal.
    fn draft_in(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        if let Some(service) = self.proposal_head() {
            let mut routed = requests.to_vec();
            crate::proposal_head::draft(&service, self, &mut routed)
        } else {
            self.draft(requests)
        }
    }

    /// Whether the backend reports prefill fill counts, so progress can be
    /// honest (optional). Upstream: the vtable's `reports_fill`.
    fn reports_fill(&self) -> bool {
        false
    }

    // The upstream vtable's presence flags and scalar switches, read by the
    // recorder wrapper (`recorder.zig:301 Recorded.backend`) and other wrappers.
    // Upstream: `backend.zig:84 Backend` fields; optional slots' non-nullness
    // becomes a `has_*` capability defaulting false.

    /// Upstream: `backend.zig:84  first_before_draft`.
    fn first_before_draft(&self) -> bool {
        false
    }

    /// Upstream: `backend.zig:86  defer_lone_draft`.
    fn defer_lone_draft(&self) -> bool {
        false
    }

    /// Upstream: `backend.zig:88  keep_full_lone`.
    fn keep_full_lone(&self) -> bool {
        false
    }

    /// Upstream: `backend.zig:90  penalties` (every draw takes `Stream.penalties`).
    fn penalties(&self) -> bool {
        false
    }

    /// Upstream: `backend.zig:94  warm_images` (default true).
    fn warm_images(&self) -> bool {
        true
    }

    /// Whether the optional `prepare_features` slot stands (default: the
    /// trait's default is a no-op for a target built with its taps).
    fn has_prepare_features(&self) -> bool {
        false
    }

    /// Whether the optional `features` slot stands (upstream
    /// `vtable.features != null`; the recorder's `attach` refuses otherwise).
    fn has_features(&self) -> bool {
        false
    }

    /// Whether the optional `cancel_prefill` slot stands.
    fn has_cancel_prefill(&self) -> bool {
        false
    }

    /// Whether the optional `prefill_many` slot stands.
    fn has_prefill_many(&self) -> bool {
        false
    }

    /// Whether the optional `draft_capacity` slot stands.
    fn has_draft_capacity(&self) -> bool {
        false
    }

    /// Whether the optional `proposal_draft` slot stands.
    fn has_proposal_draft(&self) -> bool {
        false
    }

    /// Whether the optional `unspeculate` slot stands.
    fn has_unspeculate(&self) -> bool {
        false
    }

    /// Whether the optional `probabilities` slot stands.
    fn has_probabilities(&self) -> bool {
        false
    }

    /// Whether the optional `tree` slot stands.
    fn has_tree(&self) -> bool {
        false
    }

    /// Whether the optional `alternatives` slot stands.
    fn has_alternatives(&self) -> bool {
        false
    }

    /// Whether the optional `first_row` slot stands.
    fn has_first_row(&self) -> bool {
        false
    }

    /// Whether the optional `first_masked` slot stands.
    fn has_first_masked(&self) -> bool {
        false
    }

    /// Whether the optional `held` slot stands (upstream `vtable.held`).
    fn has_held(&self) -> bool {
        false
    }

    /// Whether the backend implements a stepped prompt pass (`prefill_step`),
    /// upstream's `vtable.prefill_step != null` (`open.zig:155  pub fn fills`).
    fn has_fill_step(&self) -> bool {
        false
    }

    /// Whether the backend's prompt chunk arithmetic is invariant under a
    /// scheduler cut (upstream's `Backend.chunk_invariant`).
    fn chunk_invariant(&self) -> bool {
        false
    }

    /// Undo an early speculation whose round was cut (the drafts come from a late
    /// request instead). Upstream: optional `unspeculate`.
    fn unspeculate(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        Err(Error::Backend("the backend does not unspeculate".into()))
    }
    /// Each held draft's chance of landing, for heads that give them; false when it
    /// has none. Upstream: optional `probabilities`.
    fn probabilities(&mut self, _s: *mut Stream<'_>, _out: &mut [f64]) -> Result<bool, Error> {
        Ok(false)
    }
    /// A tree head's held drafts as host tokens and parents, read where Python
    /// reads them. Upstream: optional `tree`.
    fn tree(&mut self, _s: *mut Stream<'_>) -> Result<Option<Held>, Error> {
        Ok(None)
    }
    /// The head's best tokens and probabilities at each level it drafted for the
    /// stream (waits for the drafts). Upstream: optional `alternatives`.
    fn alternatives(
        &mut self,
        _s: *mut Stream<'_>,
        _out: &mut [Alternative],
    ) -> Result<usize, Error> {
        Ok(0)
    }
    /// The drafter's layers, told once before any forward so the target keeps only
    /// those. Upstream: optional `prepare_features`.
    fn prepare_features(&mut self, _taps: &[u32]) -> Result<(), Error> {
        Ok(())
    }
    /// Cache rows [start, start + count) of the prepared taps, within what
    /// `Features` says is held. Upstream: optional `features`.
    fn features(
        &mut self,
        _s: *mut Stream<'_>,
        _taps: &[u32],
        _start: u64,
        _count: u32,
    ) -> Result<Features, Error> {
        Err(Error::NoFeatures)
    }
    /// Whether the optional `prefill_features` slot stands (upstream
    /// `vtable.prefill_features != null`).
    fn has_prefill_features(&self) -> bool {
        false
    }
    /// The prompt pass handing `sink` each chunk's tapped rows as it makes
    /// them. Upstream: optional `prefill_features` (absent: `features` after
    /// the pass).
    ///
    /// # Errors
    /// The backend's or sink's refusal.
    fn prefill_features(
        &mut self,
        _s: *mut Stream<'_>,
        _taps: &[u32],
        _sink: FeatureSink<'_>,
    ) -> Result<(), Error> {
        Err(Error::NoFeatures)
    }
    /// The first token's logprob row (the prompt's last row) for a stream with
    /// `logprobs`. Upstream: optional `first_row`.
    fn first_row(&mut self, _s: *mut Stream<'_>) -> Result<LogprobRow, Error> {
        Err(Error::LogprobsUnsupported)
    }
    /// Whether the optional `grow` slot stands (upstream `vtable.grow != null`).
    fn has_grow(&self) -> bool {
        false
    }

    /// Whether the optional `pieces` batch slot stands.
    fn has_pieces_run(&self) -> bool {
        false
    }

    /// Whether the optional `finals` batch slot stands.
    fn has_finals(&self) -> bool {
        false
    }

    /// Whether the optional `begin`/`piece`/`finish` slots stand.
    fn has_pieces(&self) -> bool {
        false
    }

    /// Whether the optional `join` slot stands.
    fn has_join(&self) -> bool {
        false
    }

    /// A prompt in pieces between rounds (`Rounds`) instead of `prefill`:
    /// begin; returns restored prefix tokens and the miss account.
    /// Upstream: `backend.zig  begin`.
    fn begin(&mut self, _s: *mut Stream<'_>) -> Result<Begun, Error> {
        Err(Error::NoPieces)
    }

    /// Prompt rows `[start, end)` of a begun stream (`save`: the prompt's
    /// snapshot right after them). Upstream: `backend.zig  piece`.
    fn piece(
        &mut self,
        _s: *mut Stream<'_>,
        _start: u64,
        _end: u64,
        _save: bool,
    ) -> Result<(), Error> {
        Err(Error::NoPieces)
    }

    /// Finish a begun stream's prompt. Upstream: `backend.zig  finish`.
    fn finish(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        Err(Error::NoPieces)
    }

    /// `finish` minus the last row (`Config::join_tail`): true when that
    /// token is left for the first round. Upstream: `backend.zig  join`.
    fn join(&mut self, _s: *mut Stream<'_>) -> Result<bool, Error> {
        Ok(false)
    }

    /// A round's pieces in one call (`Config::piece_runs`), maybe one
    /// forward; a failure fails them all. Upstream: `backend.zig  pieces`.
    fn pieces(&mut self, _list: &[Piece<'_>]) -> Result<(), Error> {
        Err(Error::NoPieces)
    }

    /// Before a round's `finish` / `join` calls (`Config::replay_runs`): their
    /// shared work in one go. Upstream: `backend.zig  finals`.
    fn finals(&mut self, _streams: &[*mut Stream<'_>]) -> Result<(), Error> {
        Err(Error::NoPieces)
    }

    /// Whether the backend implements the preemption slots (`pool_stats`,
    /// `stream_pages`, `evict_lane`, `restore_lane`, `drop_swap`).
    fn has_preemption(&self) -> bool {
        false
    }

    /// Free and total pages in the KV page pool. Upstream: `backend.zig
    /// pool_stats`.
    fn pool_stats(&mut self) -> PoolStats {
        PoolStats::default()
    }

    /// Pages currently held on device by `s`. Upstream: `backend.zig
    /// stream_pages`.
    fn stream_pages(&mut self, _s: *mut Stream<'_>) -> u32 {
        0
    }

    /// Export `s`'s KV and recurrent state with a SHA-256 digest and free its
    /// device pages. Upstream: `backend.zig  evict_lane`.
    fn evict_lane(&mut self, _s: *mut Stream<'_>) -> Result<SwapHandle, Error> {
        Err(Error::Backend("this backend cannot evict lanes".into()))
    }

    /// Verify `swap.digest` and restore `s` onto device pages (consumes `swap`
    /// on success; the caller drops it on error). Upstream: `backend.zig
    /// restore_lane`.
    fn restore_lane(&mut self, _s: *mut Stream<'_>, _swap: SwapHandle) -> Result<(), Error> {
        Err(Error::Backend("this backend cannot restore lanes".into()))
    }

    /// Free an unconsumed swap handle. Upstream: `backend.zig  drop_swap`.
    fn drop_swap(&mut self, _swap: SwapHandle) {}

    /// The stream left the rounds: free its caches and held drafts.
    fn release(&mut self, s: *mut Stream<'_>);

    /// One prompt-pass chunk of at most `max_rows` rows when capped (0:
    /// uncapped). `Some(true)` while more rows remain, `Some(false)` when the
    /// stepped pass is done, `None` when the backend runs the pass whole
    /// instead.
    ///
    /// Upstream: `backend.zig  prefill_step`.
    fn prefill_step(&mut self, _s: *mut Stream<'_>, _max_rows: u32) -> Result<Option<bool>, Error> {
        Ok(None)
    }

    /// Keep a cancelled partial prompt before release, between
    /// `prefill_step` calls; no prompt work may run.
    ///
    /// Upstream: `backend.zig  cancel_prefill`.
    fn cancel_prefill(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        Ok(())
    }

    /// Several prompts in one pass, each as after `prefill`; false or an
    /// error leaves none prefilled.
    ///
    /// Upstream: `backend.zig  prefill_many`.
    fn prefill_many(&mut self, _ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        Ok(false)
    }

    /// Prompts of at most this many tokens `prefill_many` takes while prompts
    /// otherwise fill by chunks (0: none).
    ///
    /// Upstream: `backend.zig  many_rows`.
    fn many_rows(&self) -> u32 {
        0
    }

    /// Before a verify: false when the stream's caches find no memory for
    /// `w`'s rows (it then ends with length).
    ///
    /// Upstream: `backend.zig  grow`.
    fn grow(&mut self, _w: Window<'_>) -> bool {
        false
    }

    /// The current per-stream proposal capacity.
    ///
    /// Upstream: `backend.zig  draft_capacity`.
    fn draft_capacity(&mut self, _s: *mut Stream<'_>) -> u32 {
        0
    }

    /// Whether the target reads held drafts from the drafter itself.
    ///
    /// Upstream: `backend.zig  held`.
    fn held(&mut self, _s: *mut Stream<'_>) -> Result<bool, Error> {
        Ok(false)
    }

    /// Each held draft of the stream, into its output slice; false when the
    /// backend keeps none (optional). Upstream: the `held` vtable entry's out
    /// parameter.
    ///
    /// # Errors
    /// The backend's refusal.
    fn held_drafts(&mut self, _s: *mut Stream<'_>, _out: &mut [&mut [u32]]) -> Result<bool, Error> {
        Ok(false)
    }

    /// The first prompt position whose taps the target keeps for the stream's
    /// first draft, past its last chunk's.
    ///
    /// Upstream: `backend.zig  prompt_held`.
    fn prompt_held(&mut self, _s: *mut Stream<'_>) -> Option<u64> {
        None
    }

    /// After prompt work, synchronously write full-width vectors into the
    /// caller's host output before release.
    ///
    /// Upstream: `backend.zig  embedding`.
    fn embedding(&mut self, _s: *mut Stream<'_>, _out: &mut [f32]) -> Result<(), Error> {
        Err(Error::NoFeatures)
    }

    /// Whether the backend implements the optional `embedding` slot
    /// (upstream `vtable.embedding != null`, read by `lane_prompt_only.zig`).
    fn has_embedding(&self) -> bool {
        false
    }

    /// After a readout's prompt work, write its BF16 logits into the request's
    /// slice; its state goes at release.
    ///
    /// Upstream: `backend.zig  readout_finish`.
    fn readout_finish(&mut self, _s: *mut Stream<'_>, _out: &mut [u16]) -> Result<(), Error> {
        Err(Error::NoFeatures)
    }

    /// Whether the backend implements the optional `readout_finish` slot
    /// (upstream `vtable.readout_finish != null`, read by `lane_prompt_only.zig`).
    fn has_readout_finish(&self) -> bool {
        false
    }

    /// One logit per label at the row after `prompt` and, when `mass`, the
    /// vocabulary's logsumexp (decisions). Upstream: optional vtable `score`.
    fn score(
        &mut self,
        _prompt: &[u32],
        _labels: &[u32],
        _logits: &mut [f64],
        _mass: bool,
    ) -> Result<f64, Error> {
        Err(Error::Backend("this backend does not score".into()))
    }

    /// Each branch's label logits at trunk ++ branch's last row. A refusal is
    /// the client's error with its reason; any other failure is the engine's.
    /// Upstream: optional vtable `decide`.
    fn decide(
        &mut self,
        _trunk: &[u32],
        _branches: &[&[u32]],
        _counts: &[usize],
        _labels: &[u32],
        _logits: &mut [f64],
    ) -> Result<(), DecideError> {
        Err(DecideError::Failed("this backend does not decide".into()))
    }

    /// Whether the backend's `score` hook is present (upstream's non-null
    /// vtable slot). The host exposes `Engine.score` and `Engine.decide` only
    /// when both score and decide stand.
    fn has_score(&self) -> bool {
        false
    }

    /// Whether the backend's `decide` hook is present.
    fn has_decide(&self) -> bool {
        false
    }

    /// A driver of its own starts a stream: the prompt pass and its first token,
    /// committed; a cancel or failure releases it. Upstream: `opening`
    /// (backend.zig:132).
    ///
    /// # Safety
    ///
    /// As the trait's stream pointers: `s` must be a live, boxed stream under
    /// the crate's invariants.
    unsafe fn opening(&mut self, s: *mut Stream<'_>) -> Result<u32, Error> {
        let result = (|| -> Result<u32, Error> {
            self.prefill(s)?;
            // Safety: the invariant-checked stream pointer.
            let handle = {
                let stream = unsafe { &mut *s };
                let position = stream.prompt_len as u64;
                self.first(s, position)?
            };
            let token = self.read(handle)?;
            // Safety: commit takes the stream's own state.
            unsafe { &mut *s }.commit(&[token], &[])?;
            Ok(token)
        })();
        if result.is_err() {
            self.release(s);
        }
        result
    }
}

/// Where the round loop reads time: the depth rule's costs and a shared round's
/// overhead. Upstream: `backend.zig:142  Mark` + `Clock` (a vtable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Cost,
    Overhead,
}

pub trait Clock {
    fn start(&mut self);
    fn elapsed_ms(&mut self, mark: Mark) -> f64;
    /// A host monotonic nanosecond reading when the clock offers one
    /// (upstream `Clock.VTable.host_ns`, null by default).
    fn host_ns(&self) -> Option<i128> {
        None
    }
    /// Whether `host_ns` may be read concurrently by independent grammar workers
    /// (upstream `Clock.VTable.parallel_host_ns`, false by default).
    fn parallel_host_ns(&self) -> bool {
        false
    }
}

/// The monotonic clock production rounds read (Python time.perf_counter:
/// CLOCK_UPTIME_RAW on macOS). Upstream: `backend.zig:162  WallClock`.
#[derive(Default)]
pub struct WallClock {
    started: Option<std::time::Instant>,
}

impl Clock for WallClock {
    fn start(&mut self) {
        self.started = Some(std::time::Instant::now());
    }

    fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
        match self.started {
            Some(t) => t.elapsed().as_secs_f64() * 1e3,
            None => 0.0,
        }
    }

    fn host_ns(&self) -> Option<i128> {
        static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let base = BASE.get_or_init(std::time::Instant::now);
        Some(base.elapsed().as_nanos() as i128)
    }

    fn parallel_host_ns(&self) -> bool {
        true
    }
}

/// A clock the tests control: fixed costs, so depth decisions repeat.
/// Upstream: `fake.zig:230  FixedClock` (the clock half lives there; it belongs to
/// every backend).
#[derive(Default)]
pub struct FixedClock {
    pub calls: u64,
}

impl Clock for FixedClock {
    fn start(&mut self) {}

    fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
        self.calls += 1;
        6.0 + (self.calls % 7) as f64 * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A backend without a stepped pass says so, and the engine fills the
    /// prompt whole.
    #[test]
    fn the_default_prefill_step_runs_the_pass_whole() {
        let mut f = crate::fake::Fake::new();
        let mut s = Stream::init(crate::Spec::new("s", &[1], 4));
        assert_eq!(f.prefill_step(&mut s, 0), Ok(None));
    }
}
