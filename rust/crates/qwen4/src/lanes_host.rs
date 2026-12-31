//! Host-safe planning and validation of the Qwen4 serving adapter:
//! model keys, model facts, prompt-step cuts, verify windows, keep paths,
//! draft gates and draw-handle ownership.
//!
//! Port of the host-planning half of `zig/src/families/qwen4/lanes_adapter.zig`
//! (313 lines): `modelKey` (`:304`), `facts` (`:29`), `finalTap` (`:36`),
//! `prepareFeatures`/`features` (`:39`/`:45`), `acquire` (`:64`-`:92`),
//! `step`'s chunk cuts (`:121`-`:130`), `allocateHandle`/`read` (`:153`-`:158`,
//! `:209`-`:222`), `verify` validation and token packing (`:224`-`:250`),
//! `keep` path validation (`:279`-`:287`) and `draft` gating (`:289`-`:290`).
//!
//! Device work stays out of this module: the `Engine`/`Gpu`/`Drawer` owners,
//! `acquire`'s lane leasing and snapshot restore, `prefill`/`step`'s
//! `forward_rows` call, `first_masked`'s scratch copy and draw, `queue`'s
//! decode `forward`, `verify`'s `forward` and device readback, `keep`'s
//! state copies, `release`'s engine keep, and the lane core's vtable wiring.
//!
//! Labelled adaptations: upstream's `*Stream`/`*Lane` pointers are lane
//! indices; `L.Stream` fields are passed as plain request values; the
//! backend's device read in `read` is split into [`DrawRead::Read`] followed
//! by [`Handles::complete_read`]; and `L.Model` facts are returned as the
//! port's `tensorfold_lanes::Model` with the same six fields.

use sha2::{Digest, Sha256};
use tensorfold_engine::Sampling;
use tensorfold_lanes::Model;

use crate::draw_inputs::{self, DrawError};
use crate::state::Phase;

/// Rows a verify window may add to one shared forward (upstream `tokens: [128]u32` in `verify`).
pub const VERIFY_ROWS: usize = 128;

/// Verification row offsets (upstream `outputOffset` divides by `@sizeOf(Lane)`).
pub const OUTPUT_WORD_BYTES: usize = 4;

/// The adapter's host refusals, spelled as upstream's error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Qwen4FeatureTaps,
    Qwen4FeatureRows,
    Qwen4Context,
    Qwen4TextOnly,
    Qwen4LogprobsUnsupported,
    TokenOutOfRange,
    Qwen4EngineFailed,
    Qwen4NoStreamSlot,
    Qwen4ForeignStream,
    Qwen4KeepPath,
    Qwen4VerifyShape,
    Qwen4DuplicateStream,
    Qwen4NoDraftHead,
    Qwen4TreeUnsupported,
    Qwen4DrawPosition,
    Qwen4DrawRule,
    Qwen4DrawMask,
    Qwen4EmptyDrawMask,
    Qwen4StatePhase,
    Qwen4StateCapacity,
    Qwen4DrawHandleExhausted,
    Qwen4StaleDrawHandle,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Qwen4FeatureTaps => "Qwen4FeatureTaps",
            Error::Qwen4FeatureRows => "Qwen4FeatureRows",
            Error::Qwen4Context => "Qwen4Context",
            Error::Qwen4TextOnly => "Qwen4TextOnly",
            Error::Qwen4LogprobsUnsupported => "Qwen4LogprobsUnsupported",
            Error::TokenOutOfRange => "TokenOutOfRange",
            Error::Qwen4EngineFailed => "Qwen4EngineFailed",
            Error::Qwen4NoStreamSlot => "Qwen4NoStreamSlot",
            Error::Qwen4ForeignStream => "Qwen4ForeignStream",
            Error::Qwen4KeepPath => "Qwen4KeepPath",
            Error::Qwen4VerifyShape => "Qwen4VerifyShape",
            Error::Qwen4DuplicateStream => "Qwen4DuplicateStream",
            Error::Qwen4NoDraftHead => "Qwen4NoDraftHead",
            Error::Qwen4TreeUnsupported => "Qwen4TreeUnsupported",
            Error::Qwen4DrawPosition => "Qwen4DrawPosition",
            Error::Qwen4DrawRule => "Qwen4DrawRule",
            Error::Qwen4DrawMask => "Qwen4DrawMask",
            Error::Qwen4EmptyDrawMask => "Qwen4EmptyDrawMask",
            Error::Qwen4StatePhase => "Qwen4StatePhase",
            Error::Qwen4StateCapacity => "Qwen4StateCapacity",
            Error::Qwen4DrawHandleExhausted => "Qwen4DrawHandleExhausted",
            Error::Qwen4StaleDrawHandle => "Qwen4StaleDrawHandle",
        })
    }
}

impl std::error::Error for Error {}

impl From<DrawError> for Error {
    fn from(e: DrawError) -> Self {
        match e {
            DrawError::Qwen4DrawPosition => Error::Qwen4DrawPosition,
            DrawError::Qwen4DrawRule => Error::Qwen4DrawRule,
            DrawError::Qwen4DrawMask => Error::Qwen4DrawMask,
            DrawError::Qwen4EmptyDrawMask => Error::Qwen4EmptyDrawMask,
        }
    }
}

/// The shared prompt-cache key (`lanes_adapter.zig:304 modelKey`): the
/// legacy key hashes the config text under a version tag; an EXLR8 key also
/// binds the selected units' digest under its own tag.
#[must_use]
pub fn model_key(config: &[u8], units: Option<&[u8; 32]>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"qwen4-bf16-hf-v1\x00");
    h.update(config);
    if let Some(digest) = units {
        h.update(b"qwen4-exlr8\x00");
        h.update(digest);
    }
    h.finalize().into()
}

/// The model facts the lane core admits (`lanes_adapter.zig:29 facts`).
/// Labelled: `exact_width`/`batch_rows`/`max_streams` saturate at `u32::MAX`
/// instead of trapping on a host-impossible count.
#[must_use]
pub fn facts(window: usize, plan_rows: usize, streams: usize, copy_drafts: bool) -> Model<'static> {
    Model {
        exact_width: u32::try_from(window).unwrap_or(u32::MAX),
        hidden_rows: true,
        batch_rows: u32::try_from(plan_rows).unwrap_or(u32::MAX),
        max_streams: u32::try_from(streams).unwrap_or(u32::MAX),
        streams_exact: true,
        copy_drafts,
        ..Model::default()
    }
}

/// The one tap a drafter may read: the final hyper-connection streams, past
/// the last layer (`lanes_adapter.zig:36 finalTap`).
#[must_use]
pub fn final_tap(layers: usize) -> u32 {
    u32::try_from(layers).unwrap_or(u32::MAX)
}

/// `prepareFeatures`/`features`'s tap gate (`lanes_adapter.zig:39`, `:45`):
/// exactly the final tap.
pub fn check_feature_taps(layers: usize, taps: &[u32]) -> Result<(), Error> {
    if taps.len() != 1 || taps.first() != Some(&final_tap(layers)) {
        return Err(Error::Qwen4FeatureTaps);
    }
    Ok(())
}

/// The row span a feature read requires still in the ring
/// (`lanes_adapter.zig:45-50`): nonempty, then both endpoints checked by the
/// engine's ring rule.
pub fn check_feature_span(
    layers: usize,
    taps: &[u32],
    start: u64,
    count: u32,
) -> Result<(), Error> {
    check_feature_taps(layers, taps)?;
    if count == 0 {
        return Err(Error::Qwen4FeatureRows);
    }
    start
        .checked_add(u64::from(count) - 1)
        .ok_or(Error::Qwen4FeatureRows)?;
    Ok(())
}

/// One stream's admission request (`lanes_adapter.zig:64 acquire`'s `s`).
pub struct AcquireRequest<'a> {
    pub prompt_len: usize,
    pub max_new: u32,
    pub images: usize,
    pub embedding: bool,
    pub logprobs: bool,
    pub prompt_logprobs: bool,
    pub prompt: &'a [u32],
}

/// The admission gates of `acquire` in upstream order
/// (`lanes_adapter.zig:65`-`:70`): engine health, context capacity, text-only,
/// logprobs, prompt tokens, then a free lane/slot.
pub fn check_acquire(
    capacity: usize,
    vocab: usize,
    healthy: bool,
    free_lane: bool,
    req: &AcquireRequest<'_>,
) -> Result<(), Error> {
    if !healthy {
        return Err(Error::Qwen4EngineFailed);
    }
    if req.prompt_len == 0
        || req.prompt_len > capacity
        || req.max_new as usize > capacity - req.prompt_len
    {
        return Err(Error::Qwen4Context);
    }
    if req.images > 0 || req.embedding {
        return Err(Error::Qwen4TextOnly);
    }
    if req.logprobs || req.prompt_logprobs {
        return Err(Error::Qwen4LogprobsUnsupported);
    }
    if req.prompt.iter().any(|&token| token as usize >= vocab) {
        return Err(Error::TokenOutOfRange);
    }
    if !free_lane {
        return Err(Error::Qwen4NoStreamSlot);
    }
    Ok(())
}

/// The end of the next prompt chunk (`lanes_adapter.zig:121`-`:130`): at
/// most the engine's window, cut earlier at the next stream chunk or the
/// next reuse mark. Returns `prompt_len` when the prompt is complete.
#[must_use]
pub fn step_end(
    filled: usize,
    prompt_len: usize,
    window: usize,
    chunks: &[u32],
    marks: &[u32],
) -> usize {
    if filled >= prompt_len {
        return prompt_len;
    }
    let mut end = prompt_len.min(filled.saturating_add(window));
    for &cut in chunks {
        let cut = cut as usize;
        if cut > filled {
            end = end.min(cut);
            break;
        }
    }
    for &cut in marks {
        let cut = cut as usize;
        if cut > filled {
            end = end.min(cut);
            break;
        }
    }
    end
}

/// One verify window's host-visible fields (`backend.zig:11 Window` read by
/// `lanes_adapter.zig:230`-`:246`), with its lane's state facts.
#[derive(Clone, Copy)]
pub struct VerifyWindow<'a> {
    pub stream: usize,
    pub pending: u32,
    pub held: u32,
    pub early: bool,
    pub tokens: &'a [u32],
    pub parents: Option<&'a [i32]>,
    pub positions: &'a [u64],
    pub masks: &'a [u32],
    pub sampling: Option<&'a Sampling>,
    pub phase: Phase,
    pub pos: usize,
    pub capacity: usize,
}

impl VerifyWindow<'_> {
    /// Upstream `Window.rows`: the pending row, the held drafts and host drafts.
    #[must_use]
    pub fn rows(&self) -> usize {
        1 + self.held as usize + self.tokens.len()
    }
}

/// One window's result view lengths (`backend.zig:29 Verified`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyOutput {
    pub sampled_len: usize,
    pub drafts_len: usize,
    pub rows_len: usize,
}

/// The shared round the verify windows plan: each window's row count and
/// the packed tokens, pending row first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyPlan {
    pub rows: Vec<usize>,
    pub tokens: Vec<u32>,
}

/// Validate the verify windows and pack their tokens without queueing any
/// forward (`lanes_adapter.zig:224`-`:250`).
pub fn check_verify(
    lanes: usize,
    window: usize,
    vocab: usize,
    windows: &[VerifyWindow<'_>],
    out: &[VerifyOutput],
) -> Result<VerifyPlan, Error> {
    if windows.is_empty() || windows.len() != out.len() || windows.len() > lanes {
        return Err(Error::Qwen4VerifyShape);
    }
    let mut tokens = Vec::new();
    let mut rows = Vec::with_capacity(windows.len());
    for (i, w) in windows.iter().enumerate() {
        if w.stream >= lanes {
            return Err(Error::Qwen4ForeignStream);
        }
        if windows[..i].iter().any(|prior| prior.stream == w.stream) {
            return Err(Error::Qwen4DuplicateStream);
        }
        if w.phase != Phase::Ready && w.phase != Phase::Verified {
            return Err(Error::Qwen4StatePhase);
        }
        let n = w.rows();
        if n > w.capacity.saturating_sub(w.pos) {
            return Err(Error::Qwen4StateCapacity);
        }
        if w.pending as usize >= vocab {
            return Err(Error::TokenOutOfRange);
        }
        if w.tokens.iter().any(|&token| token as usize >= vocab) {
            return Err(Error::TokenOutOfRange);
        }
        if w.held != 0 || w.early {
            return Err(Error::Qwen4NoDraftHead);
        }
        let result = out[i];
        if n > window
            || n > VERIFY_ROWS - tokens.len()
            || w.positions.len() != n
            || result.sampled_len != n
            || result.drafts_len != w.tokens.len()
            || result.rows_len != 0
        {
            return Err(Error::Qwen4VerifyShape);
        }
        if let Some(parents) = w.parents {
            if parents.len() != n {
                return Err(Error::Qwen4VerifyShape);
            }
            for (r, &parent) in parents.iter().enumerate() {
                let expected = i32::try_from(r)
                    .ok()
                    .and_then(|r| r.checked_sub(1))
                    .ok_or(Error::Qwen4TreeUnsupported)?;
                if parent != expected {
                    return Err(Error::Qwen4TreeUnsupported);
                }
            }
        }
        for (r, &pos) in w.positions.iter().enumerate() {
            let expected = w.pos + r + 1;
            if pos != expected as u64 {
                return Err(Error::Qwen4DrawPosition);
            }
        }
        draw_inputs::check(vocab, w.positions, w.sampling, w.masks)?;
        tokens.push(w.pending);
        tokens.extend_from_slice(w.tokens);
        rows.push(n);
    }
    Ok(VerifyPlan { rows, tokens })
}

/// Validate keep paths and return the rows each window keeps
/// (`lanes_adapter.zig:279`-`:287`): one path a window, an accepted prefix
/// of kept rows in order.
pub fn check_keep_paths(windows: &[usize], paths: &[&[u32]]) -> Result<Vec<usize>, Error> {
    if windows.len() != paths.len() {
        return Err(Error::Qwen4VerifyShape);
    }
    let mut kept = Vec::with_capacity(windows.len());
    for (&rows, path) in windows.iter().zip(paths) {
        if path.len() > rows {
            return Err(Error::Qwen4KeepPath);
        }
        for (i, &row) in path.iter().enumerate() {
            if row as usize != i {
                return Err(Error::Qwen4KeepPath);
            }
        }
        kept.push(path.len());
    }
    Ok(kept)
}

/// One draft request (`backend.zig` DraftRequest) as `lanes_adapter.zig:289
/// draft` reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftRequest {
    pub depth: u32,
    pub lanes: Option<usize>,
    pub early: bool,
}

/// Qwen4 has no learned head here: every draft must be a plain chain
/// (`lanes_adapter.zig:289`-`:290`).
pub fn check_draft_requests(requests: &[DraftRequest]) -> Result<(), Error> {
    if requests
        .iter()
        .any(|r| r.depth != 0 || r.lanes.is_some() || r.early)
    {
        return Err(Error::Qwen4NoDraftHead);
    }
    Ok(())
}

/// One lane's draw-handle slot (`lanes_adapter.zig:15 Lane`'s handle fields
/// and stream occupancy, the latter represented by `occupied`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneHandle {
    pub occupied: bool,
    pub handle: u64,
    pub value: Option<u32>,
}

/// The result of a host-side handle read: cached, or the lane whose device
/// output the caller must read and then cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawRead {
    Cached(u32),
    Read { lane: usize },
}

/// Stable draw handles per lane (`lanes_adapter.zig:153 allocateHandle`,
/// `:226 read`, `:295 release`'s lane reset).
#[derive(Clone, Debug)]
pub struct Handles {
    lanes: Vec<LaneHandle>,
    next_handle: u64,
}

impl Handles {
    /// Fresh handles from 1 with every lane occupied (upstream `init`).
    #[must_use]
    pub fn new(lanes: usize) -> Self {
        Self {
            lanes: vec![
                LaneHandle {
                    occupied: true,
                    ..LaneHandle::default()
                };
                lanes
            ],
            next_handle: 1,
        }
    }

    /// Test seam for the handle-exhaustion gate; upstream initializes `next_handle = 1`.
    #[must_use]
    pub fn starting(lanes: usize, next_handle: u64) -> Self {
        Self {
            lanes: vec![
                LaneHandle {
                    occupied: true,
                    ..LaneHandle::default()
                };
                lanes
            ],
            next_handle,
        }
    }

    /// Allocate the lane's next handle (`lanes_adapter.zig:153`): the
    /// counter saturating at `u64::MAX` refuses instead of wrapping, and any
    /// cached value is cleared.
    pub fn allocate(&mut self, lane: usize) -> Result<u64, Error> {
        let slot = self.lanes.get_mut(lane).ok_or(Error::Qwen4ForeignStream)?;
        if self.next_handle == u64::MAX {
            return Err(Error::Qwen4DrawHandleExhausted);
        }
        slot.handle = self.next_handle;
        self.next_handle += 1;
        slot.value = None;
        Ok(slot.handle)
    }

    /// Read a handle (`lanes_adapter.zig:209`): an unhealthy engine refuses
    /// first; a released lane or unknown/zero handle is stale.
    pub fn read(&self, handle: u64, healthy: bool) -> Result<DrawRead, Error> {
        if !healthy {
            return Err(Error::Qwen4EngineFailed);
        }
        for (lane, slot) in self.lanes.iter().enumerate() {
            if slot.occupied && slot.handle == handle && handle != 0 {
                return Ok(match slot.value {
                    Some(value) => DrawRead::Cached(value),
                    None => DrawRead::Read { lane },
                });
            }
        }
        Err(Error::Qwen4StaleDrawHandle)
    }

    /// Cache the token read from the lane's device output
    /// (`lanes_adapter.zig:219`).
    pub fn complete_read(&mut self, lane: usize, value: u32) -> Result<(), Error> {
        let slot = self.lanes.get_mut(lane).ok_or(Error::Qwen4ForeignStream)?;
        slot.value = Some(value);
        Ok(())
    }

    /// Release the lane's stream (`lanes_adapter.zig:292` resets `lane.*`):
    /// its handle becomes stale.
    pub fn release(&mut self, lane: usize) {
        if let Some(slot) = self.lanes.get_mut(lane) {
            *slot = LaneHandle::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha_hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use std::fmt::Write as _;
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    #[test]
    fn model_key_binds_config_and_exlr8_units() {
        // port-added: pins lanes_adapter.zig:304 modelKey's two hashes.
        let legacy = model_key(b"{}", None);
        let mut expect = Sha256::new();
        expect.update(b"qwen4-bf16-hf-v1\x00");
        expect.update(b"{}");
        let expect: [u8; 32] = expect.finalize().into();
        assert_eq!(legacy, expect);
        let units = [0x5au8; 32];
        let mut expect = Sha256::new();
        expect.update(b"qwen4-bf16-hf-v1\x00");
        expect.update(b"{}");
        expect.update(b"qwen4-exlr8\x00");
        expect.update(units);
        let expect: [u8; 32] = expect.finalize().into();
        assert_eq!(model_key(b"{}", Some(&units)), expect);
        assert_ne!(legacy, model_key(b"{}", Some(&units)));
        assert_ne!(legacy, model_key(b"[]", None));
        assert_eq!(sha_hex(&legacy).len(), 64);
    }

    #[test]
    fn facts_and_feature_taps_name_the_final_layer() {
        // adapted: lanes_adapter.zig:29 facts, :36 finalTap, :39/:45 tap gate.
        let f = facts(16, 32, 4, true);
        assert_eq!(f.exact_width, 16);
        assert!(f.hidden_rows);
        assert_eq!(f.batch_rows, 32);
        assert_eq!(f.max_streams, 4);
        assert!(f.streams_exact);
        assert!(f.copy_drafts);
        assert_eq!(final_tap(24), 24);
        assert_eq!(check_feature_taps(24, &[24]), Ok(()));
        assert_eq!(check_feature_taps(24, &[]), Err(Error::Qwen4FeatureTaps));
        assert_eq!(check_feature_taps(24, &[23]), Err(Error::Qwen4FeatureTaps));
        assert_eq!(
            check_feature_taps(24, &[24, 24]),
            Err(Error::Qwen4FeatureTaps)
        );
        assert_eq!(check_feature_span(24, &[24], 0, 1), Ok(()));
        assert_eq!(
            check_feature_span(24, &[24], 0, 0),
            Err(Error::Qwen4FeatureRows)
        );
        assert_eq!(
            check_feature_span(24, &[23], 0, 1),
            Err(Error::Qwen4FeatureTaps)
        );
        assert_eq!(
            check_feature_span(24, &[24], u64::MAX, 2),
            Err(Error::Qwen4FeatureRows)
        );
    }

    fn request(prompt: &[u32]) -> AcquireRequest<'_> {
        AcquireRequest {
            prompt_len: prompt.len(),
            max_new: 4,
            images: 0,
            embedding: false,
            logprobs: false,
            prompt_logprobs: false,
            prompt,
        }
    }

    #[test]
    fn acquire_gates_follow_upstream_order() {
        // adapted: lanes_adapter.zig:64-92 acquire's refusal order.
        let ok = request(&[0, 1, 2]);
        assert_eq!(check_acquire(32, 100, true, true, &ok), Ok(()));
        assert_eq!(
            check_acquire(32, 100, false, true, &ok),
            Err(Error::Qwen4EngineFailed)
        );
        assert_eq!(
            check_acquire(32, 100, true, false, &ok),
            Err(Error::Qwen4NoStreamSlot)
        );
        // context: empty prompt, prompt over capacity, reply over the remainder
        let empty = request(&[]);
        assert_eq!(
            check_acquire(32, 100, true, true, &empty),
            Err(Error::Qwen4Context)
        );
        let mut long = request(&[0, 1, 2]);
        long.prompt_len = 33;
        assert_eq!(
            check_acquire(32, 100, true, true, &long),
            Err(Error::Qwen4Context)
        );
        let mut tight = request(&[0, 1, 2]);
        tight.prompt_len = 30;
        tight.max_new = 3;
        assert_eq!(
            check_acquire(32, 100, true, true, &tight),
            Err(Error::Qwen4Context)
        );
        tight.max_new = 2;
        assert_eq!(check_acquire(32, 100, true, true, &tight), Ok(()));
        // text-only before logprobs before tokens before slots
        let mut bad = request(&[100]);
        bad.images = 1;
        bad.logprobs = true;
        assert_eq!(
            check_acquire(32, 100, true, false, &bad),
            Err(Error::Qwen4TextOnly)
        );
        bad.images = 0;
        bad.embedding = true;
        assert_eq!(
            check_acquire(32, 100, true, false, &bad),
            Err(Error::Qwen4TextOnly)
        );
        bad.embedding = false;
        assert_eq!(
            check_acquire(32, 100, true, false, &bad),
            Err(Error::Qwen4LogprobsUnsupported)
        );
        bad.logprobs = false;
        bad.prompt_logprobs = true;
        assert_eq!(
            check_acquire(32, 100, true, false, &bad),
            Err(Error::Qwen4LogprobsUnsupported)
        );
        bad.prompt_logprobs = false;
        assert_eq!(
            check_acquire(32, 100, true, false, &bad),
            Err(Error::TokenOutOfRange)
        );
        let ok = request(&[0, 1, 2]);
        assert_eq!(
            check_acquire(32, 100, true, false, &ok),
            Err(Error::Qwen4NoStreamSlot)
        );
    }

    #[test]
    fn step_cuts_at_window_chunks_and_reuse_marks() {
        // adapted: lanes_adapter_test.zig:78 cold-cut prompt hooks (:3 of 6, then 6)
        // and lanes_adapter.zig:121-130 step boundaries.
        assert_eq!(step_end(0, 6, 4, &[3], &[]), 3);
        assert_eq!(step_end(3, 6, 4, &[3], &[]), 6);
        assert_eq!(step_end(0, 8, 4, &[], &[]), 4);
        assert_eq!(step_end(4, 8, 4, &[], &[]), 8);
        // a cut at or below the filled frontier is ignored; the first later cut wins
        assert_eq!(step_end(4, 20, 4, &[2, 3, 6, 10], &[]), 6);
        assert_eq!(step_end(4, 20, 4, &[3], &[7, 9]), 7);
        // the earliest later chunk or reuse mark cuts, even when the mark precedes the chunk
        assert_eq!(step_end(4, 20, 4, &[6], &[5, 7]), 5);
        // window caps a later cut, and fill at/past the prompt is complete
        assert_eq!(step_end(4, 20, 4, &[12], &[10]), 8);
        assert_eq!(step_end(6, 6, 4, &[8], &[9]), 6);
        assert_eq!(step_end(7, 6, 4, &[], &[]), 6);
    }

    fn window<'a>(
        stream: usize,
        pending: u32,
        tokens: &'a [u32],
        positions: &'a [u64],
        pos: usize,
        capacity: usize,
    ) -> VerifyWindow<'a> {
        VerifyWindow {
            stream,
            pending,
            held: 0,
            early: false,
            tokens,
            parents: None,
            positions,
            masks: &[],
            sampling: None,
            phase: Phase::Ready,
            pos,
            capacity,
        }
    }

    #[test]
    fn verify_packs_tokens_and_refuses_bad_windows_before_forward() {
        // adapted: lanes_adapter_test.zig:78 shared verify (2-row and 1-row windows,
        // bad position refused before any begin), lanes_adapter.zig:224-250.
        let two = VerifyOutput {
            sampled_len: 3,
            drafts_len: 2,
            rows_len: 0,
        };
        let one = VerifyOutput {
            sampled_len: 1,
            drafts_len: 0,
            rows_len: 0,
        };
        let tokens = [2u32, 3];
        let positions = [7u64, 8, 9];
        let other_positions = [3u64];
        let windows = [
            window(0, 1, &tokens, &positions, 6, 64),
            window(1, 7, &[], &other_positions, 2, 64),
        ];
        let out = [two, one];
        let plan = check_verify(4, 4, 100, &windows, &out).expect("valid windows");
        assert_eq!(plan.rows, vec![3, 1]);
        assert_eq!(plan.tokens, vec![1, 2, 3, 7]);

        // later position must be state.pos + r + 1 (the test's bad {99})
        let mut bad = windows;
        bad[1].positions = &[99];
        assert_eq!(
            check_verify(4, 4, 100, &bad, &out),
            Err(Error::Qwen4DrawPosition)
        );
        // duplicate stream
        let mut dup = windows;
        dup[1].stream = 0;
        assert_eq!(
            check_verify(4, 4, 100, &dup, &out),
            Err(Error::Qwen4DuplicateStream)
        );
        assert_eq!(
            check_verify(1, 4, 100, &windows, &out),
            Err(Error::Qwen4VerifyShape)
        );
        assert_eq!(
            check_verify(4, 4, 100, &windows[..1], &out),
            Err(Error::Qwen4VerifyShape)
        );
        assert_eq!(
            check_verify(4, 4, 100, &[], &[]),
            Err(Error::Qwen4VerifyShape)
        );
        // foreign lane, phase, capacity, token bounds, held drafts
        let mut w = windows[..1].to_vec();
        w[0].stream = 4;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4ForeignStream)
        );
        let mut w = windows[..1].to_vec();
        w[0].phase = Phase::Working;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4StatePhase)
        );
        let mut w = windows[..1].to_vec();
        w[0].capacity = 8;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4StateCapacity)
        );
        let mut w = windows[..1].to_vec();
        w[0].pending = 100;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::TokenOutOfRange)
        );
        let big_tokens = [2u32, 100];
        let w = [window(0, 1, &big_tokens, &positions, 6, 64)];
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::TokenOutOfRange)
        );
        let mut w = windows[..1].to_vec();
        w[0].held = 1;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4NoDraftHead)
        );
        let mut w = windows[..1].to_vec();
        w[0].early = true;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4NoDraftHead)
        );
        // window width cap, positions/shape mismatch, output shape mismatch
        let wide_tokens = [2u32, 3, 4, 5];
        let wide_positions = [7u64, 8, 9, 10, 11];
        let wide = [window(0, 1, &wide_tokens, &wide_positions, 6, 64)];
        let wide_out = [VerifyOutput {
            sampled_len: 5,
            drafts_len: 4,
            rows_len: 0,
        }];
        assert_eq!(
            check_verify(4, 4, 100, &wide, &wide_out),
            Err(Error::Qwen4VerifyShape)
        );
        let mut w = windows[..1].to_vec();
        w[0].positions = &[7, 8];
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4VerifyShape)
        );
        let wrong_sampled = [VerifyOutput {
            sampled_len: 2,
            drafts_len: 2,
            rows_len: 0,
        }];
        assert_eq!(
            check_verify(4, 4, 100, &windows[..1], &wrong_sampled),
            Err(Error::Qwen4VerifyShape)
        );
        let wrong_drafts = [VerifyOutput {
            sampled_len: 3,
            drafts_len: 1,
            rows_len: 0,
        }];
        assert_eq!(
            check_verify(4, 4, 100, &windows[..1], &wrong_drafts),
            Err(Error::Qwen4VerifyShape)
        );
        let wrong_rows = [VerifyOutput {
            sampled_len: 3,
            drafts_len: 2,
            rows_len: 1,
        }];
        assert_eq!(
            check_verify(4, 4, 100, &windows[..1], &wrong_rows),
            Err(Error::Qwen4VerifyShape)
        );
        // parents: a chain is -1, 0, 1; a stray parent is a tree (unsupported)
        let mut w = windows[..1].to_vec();
        w[0].parents = Some(&[-1, 0, 1]);
        assert_eq!(check_verify(4, 4, 100, &w, &out[..1]), Ok(plan_for_three()));
        let mut w = windows[..1].to_vec();
        w[0].parents = Some(&[-1, 0]);
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4VerifyShape)
        );
        let mut w = windows[..1].to_vec();
        w[0].parents = Some(&[-1, 0, 0]);
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4TreeUnsupported)
        );
        // draw rule: a negative temperature refuses after positions pass
        let sampling = Sampling {
            temperature: -1.0,
            top_p: 1.0,
            min_p: 0.0,
            ..Sampling::default()
        };
        let mut w = windows[..1].to_vec();
        w[0].sampling = Some(&sampling);
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4DrawRule)
        );
        // grammar mask: rows x words (3 rows x ceil(100/32) = 12 words), each with a real vocabulary bit
        let masks = [1u32; 12];
        let mut w = windows[..1].to_vec();
        w[0].masks = &masks;
        assert_eq!(check_verify(4, 4, 100, &w, &out[..1]), Ok(plan_for_three()));
        let mut empty_masks = [1u32; 12];
        empty_masks[4..8].fill(0);
        let mut w = windows[..1].to_vec();
        w[0].masks = &empty_masks;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4EmptyDrawMask)
        );
        let short_masks = [1u32; 11];
        let mut w = windows[..1].to_vec();
        w[0].masks = &short_masks;
        assert_eq!(
            check_verify(4, 4, 100, &w, &out[..1]),
            Err(Error::Qwen4DrawMask)
        );
    }

    fn plan_for_three() -> VerifyPlan {
        VerifyPlan {
            rows: vec![3],
            tokens: vec![1, 2, 3],
        }
    }

    #[test]
    fn keep_paths_and_draft_requests_match_the_adapter_gates() {
        // adapted: lanes_adapter_test.zig:78 bad keep path {0,2} then {0,1};
        // lanes_adapter.zig:279-290 keep and draft.
        let windows = [3usize, 1];
        assert_eq!(check_keep_paths(&windows, &[&[0, 1], &[0]]), Ok(vec![2, 1]));
        assert_eq!(check_keep_paths(&windows, &[&[0], &[]]), Ok(vec![1, 0]));
        assert_eq!(
            check_keep_paths(&windows, &[&[0, 2], &[0]]),
            Err(Error::Qwen4KeepPath)
        );
        assert_eq!(
            check_keep_paths(&windows, &[&[0, 1], &[0, 1]]),
            Err(Error::Qwen4KeepPath)
        );
        assert_eq!(
            check_keep_paths(&windows, &[&[0, 1]]),
            Err(Error::Qwen4VerifyShape)
        );
        assert_eq!(
            check_draft_requests(&[DraftRequest {
                depth: 0,
                lanes: None,
                early: false,
            }]),
            Ok(())
        );
        for bad in [
            DraftRequest {
                depth: 1,
                lanes: None,
                early: false,
            },
            DraftRequest {
                depth: 0,
                lanes: Some(2),
                early: false,
            },
            DraftRequest {
                depth: 0,
                lanes: None,
                early: true,
            },
        ] {
            assert_eq!(check_draft_requests(&[bad]), Err(Error::Qwen4NoDraftHead));
        }
    }

    #[test]
    fn draw_handles_are_unique_cached_and_stale_after_release() {
        // adapted: lanes_adapter_test.zig:78 handles lh/rh, cached reads and the
        // released handle becoming Qwen4StaleDrawHandle; lanes_adapter.zig:153,209,292.
        let mut handles = Handles::new(2);
        assert_eq!(handles.read(0, true), Err(Error::Qwen4StaleDrawHandle));
        let left = handles.allocate(0).expect("first handle");
        let right = handles.allocate(1).expect("second handle");
        assert_eq!((left, right), (1, 2));
        assert_ne!(left, right);
        assert_eq!(handles.read(left, true), Ok(DrawRead::Read { lane: 0 }));
        assert_eq!(handles.read(right, true), Ok(DrawRead::Read { lane: 1 }));
        handles.complete_read(0, 0).expect("cache left");
        assert_eq!(handles.read(left, true), Ok(DrawRead::Cached(0)));
        assert_eq!(handles.read(left, false), Err(Error::Qwen4EngineFailed));
        // reallocating a lane invalidates its old handle and any cached value
        let again = handles.allocate(0).expect("third handle");
        assert_eq!(again, 3);
        assert_eq!(handles.read(left, true), Err(Error::Qwen4StaleDrawHandle));
        handles.complete_read(0, 7).expect("cache third");
        assert_eq!(handles.read(again, true), Ok(DrawRead::Cached(7)));
        handles.release(0);
        assert_eq!(handles.read(again, true), Err(Error::Qwen4StaleDrawHandle));
        assert_eq!(handles.read(0, true), Err(Error::Qwen4StaleDrawHandle));
        assert_eq!(handles.read(right, true), Ok(DrawRead::Read { lane: 1 }));
        assert_eq!(handles.allocate(2), Err(Error::Qwen4ForeignStream));
        // the counter refuses at u64::MAX instead of wrapping
        let mut exhausted = Handles::starting(1, u64::MAX);
        assert_eq!(exhausted.allocate(0), Err(Error::Qwen4DrawHandleExhausted));
        let mut last = Handles::starting(1, u64::MAX - 1);
        assert_eq!(last.allocate(0), Ok(u64::MAX - 1));
        assert_eq!(last.allocate(0), Err(Error::Qwen4DrawHandleExhausted));
    }
}
