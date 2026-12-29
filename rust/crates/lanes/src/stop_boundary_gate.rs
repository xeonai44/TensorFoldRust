//! Stateful hybrid fake backend and fault-injection exactness gate for interior
//! draft-block stop boundaries.
//!
//! Port of `zig/src/core/lanes/stop_boundary_gate.zig` (317 lines). The stateful
//! target backend and external drafter are shared with the tests through
//! `Rc<RefCell<_>>` wrappers (the port of upstream's raw context pointers), so
//! release-time `last_snapshot`, `last_pos` and `last_hash` stay observable
//! after the engine releases its borrow.
//!
//! Labelled adaptations:
//! - Upstream's `anyerror` tags become [`GateError`] (a small enum mirroring the
//!   names) for the pure helpers, while backend/drafter refusals go through
//!   [`crate::Error::Backend`] (`Unsupported`, `UnknownStream`, ...).
//! - The target's `features` slot returns a handle into a shared
//!   [`FeatureLink`] table instead of a host pointer to its history; the
//!   external drafter reads the rows back through the same table. This keeps
//!   the feature handoff safe without raw pointer dereferences while matching
//!   upstream's row-for-row absorb semantics.
//! - Zig's `std.mem.sliceAsBytes` over `u32`/`u64` slices is the native-endian
//!   bytes here, hashed with `tensorfold_core::wyhash::Wyhash` (Zig's Wyhash).

use crate::backend::{
    Backend, DraftRequest, Dtype, Features, Feed, Space, Verified, Window,
};
use crate::drafter::{Absorb, Drafter, Facts, Hold};
use crate::stream::Stream;
use crate::Error;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use tensorfold_core::wyhash::Wyhash;
use tensorfold_engine::Sampling;

pub const VOCAB: u32 = 128;
pub const PAGE_SIZE: usize = 4;
pub const NORMAL_VOCAB: u32 = 120;
pub const STOP_MULTI: [u32; 3] = [121, 122, 123];
pub const THINK_END_TOKEN: u32 = 124;
pub const STOP_SINGLE_TOKEN: u32 = 125;
pub const TOOL_CLOSE_TOKEN: u32 = 126;
pub const EOS_TOKEN: u32 = 127;
const INIT_REC: u64 = 0x6a09_e667_f3bc_c908;

/// Fault injection flags used to self-test that the gate reliably catches
/// rollback bugs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Faults {
    pub off_by_one_kv: bool,
    pub stale_recurrent: bool,
    pub unrolled_drafter: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Override {
    pub pos: usize,
    pub token: u32,
}

/// Post-stop state snapshot captured at stream release for exact verification
/// and multi-turn resumption.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub kv_tokens: Option<Vec<u32>>,
    pub kv_len: usize,
    pub kv_page_hash: u64,
    pub recurrent_hash: u64,
    pub imprint_key: u64,
    pub drafter_pos: Option<usize>,
    pub drafter_hash: Option<u64>,
    pub stop_round_width: usize,
}

impl Snapshot {
    /// Upstream's `deinit`: drop the copied KV tokens and reset every field.
    pub fn deinit(&mut self) {
        *self = Snapshot::default();
    }
}

/// The gate helpers' refusals (upstream's `anyerror` tags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateError {
    EmptyMask,
    KvLenMismatch,
    KvPageHashMismatch,
    RecurrentHashMismatch,
    ImprintKeyMismatch,
    DrafterPosMismatch,
    DrafterHashMismatch,
}

impl GateError {
    pub fn name(self) -> &'static str {
        match self {
            GateError::EmptyMask => "EmptyMask",
            GateError::KvLenMismatch => "KvLenMismatch",
            GateError::KvPageHashMismatch => "KvPageHashMismatch",
            GateError::RecurrentHashMismatch => "RecurrentHashMismatch",
            GateError::ImprintKeyMismatch => "ImprintKeyMismatch",
            GateError::DrafterPosMismatch => "DrafterPosMismatch",
            GateError::DrafterHashMismatch => "DrafterHashMismatch",
        }
    }
}

impl std::fmt::Display for GateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for GateError {}

impl From<GateError> for Error {
    fn from(e: GateError) -> Self {
        Error::Backend(e.name().to_owned())
    }
}

fn tokens_bytes(tokens: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for &t in tokens {
        bytes.extend_from_slice(&t.to_ne_bytes());
    }
    bytes
}

/// Exact `prompt_imprint.Imprint.keyOf` formula (Wyhash seed 0x1e47 over u32
/// token bytes).
pub fn imprint_key(tokens: &[u32]) -> u64 {
    Wyhash::hash(0x1e47, &tokens_bytes(tokens))
}

/// Page-granular KV Wyhash folding each page of `PAGE_SIZE` tokens
/// individually with its page index.
pub fn kv_page_hash(tokens: &[u32]) -> u64 {
    let mut acc = Wyhash::init(0x4b56_5047);
    acc.update(&(tokens.len() as u64).to_ne_bytes());
    let mut page: u64 = 0;
    while (page as usize) * PAGE_SIZE < tokens.len() {
        let off = (page as usize) * PAGE_SIZE;
        let end = (off + PAGE_SIZE).min(tokens.len());
        let ph = Wyhash::hash(
            0x4b56_0000u64.wrapping_add(page),
            &tokens_bytes(&tokens[off..end]),
        );
        acc.update(&ph.to_ne_bytes());
        page += 1;
    }
    acc.final_()
}

/// Sequential DeltaNet/recurrent transition over (state, position, token).
pub fn step_recurrent(st: u64, pos: usize, tok: u32) -> u64 {
    let w = [st, pos as u64, u64::from(tok)];
    let mut bytes = [0u8; 24];
    for (i, v) in w.iter().enumerate() {
        bytes[i * 8..(i + 1) * 8].copy_from_slice(&v.to_ne_bytes());
    }
    Wyhash::hash(0xde17a, &bytes)
}

pub fn recurrent_hash(tokens: &[u32]) -> u64 {
    let mut r = INIT_REC;
    for (i, &tok) in tokens.iter().enumerate() {
        r = step_recurrent(r, i, tok);
    }
    r
}

pub fn drafter_hash(tokens: &[u32]) -> u64 {
    Wyhash::hash(0xd4af7, &tokens_bytes(tokens))
}

pub fn grammar_allows(step: usize, tok: u32) -> bool {
    tok == TOOL_CLOSE_TOKEN
        || (tok < NORMAL_VOCAB && (tok as usize + step) % 2 == 0)
}

fn mask_allows(mask: &[u32], token: u32) -> bool {
    let word = (token / 32) as usize;
    word < mask.len() && (mask[word] & (1u32 << (token % 32))) != 0
}

/// Deterministic target token draw at `history_len`, honoring overrides,
/// sampling key, and grammar mask.
pub fn draw_token(
    rec: u64,
    history_len: usize,
    smp: Option<Sampling>,
    pos: u64,
    overrides: &[Override],
    mask: &[u32],
) -> Result<u32, GateError> {
    for ov in overrides {
        if ov.pos == history_len && (mask.is_empty() || mask_allows(mask, ov.token)) {
            return Ok(ov.token);
        }
    }
    let mut h = Wyhash::hash(pos, &rec.to_ne_bytes());
    if let Some(st) = smp {
        h ^= crate::sampling::key_bits(st.seed, pos, 0);
    }
    let pick = (h % u64::from(NORMAL_VOCAB)) as u32;
    if mask.is_empty() {
        return Ok(pick);
    }
    for off in 0..NORMAL_VOCAB {
        let c = (pick + off) % NORMAL_VOCAB;
        if mask_allows(mask, c) {
            return Ok(c);
        }
    }
    Err(GateError::EmptyMask)
}

/// Draft token prediction keeping full speculative width across grammar
/// termination via a legal non-stop token.
pub fn draft_token(
    rec: u64,
    len: usize,
    smp: Option<Sampling>,
    pos: u64,
    overrides: &[Override],
    mask_step: Option<usize>,
    miss_at: Option<usize>,
) -> Result<u32, GateError> {
    let mut mask_buf = [0u32; 4];
    if let Some(st) = mask_step {
        for tok in 0..VOCAB {
            if grammar_allows(st, tok) {
                mask_buf[(tok / 32) as usize] |= 1u32 << (tok % 32);
            }
        }
    }
    let tok = draw_token(
        rec,
        len,
        smp,
        pos,
        overrides,
        if mask_step.is_some() { &mask_buf } else { &[] },
    )?;
    if let Some(st) = mask_step {
        if tok == TOOL_CLOSE_TOKEN {
            return Ok((st % 2) as u32);
        }
    }
    Ok(if miss_at == Some(len) {
        (tok + 1) % NORMAL_VOCAB
    } else {
        tok
    })
}

#[allow(clippy::too_many_arguments)]
fn fill_drafts(
    dst: &mut Vec<u32>,
    rec: u64,
    base_len: usize,
    pending: u32,
    pos: u64,
    depth: u32,
    smp: Option<Sampling>,
    overrides: &[Override],
    prompt_len: Option<usize>,
    miss_at: Option<usize>,
) -> Result<(), GateError> {
    dst.clear();
    let mut cur = step_recurrent(rec, base_len, pending);
    let g_base = prompt_len.map(|pl| base_len + 1 - pl);
    for (j, len) in (0..depth as usize).zip(base_len + 1..) {
        let tok = draft_token(
            cur,
            len,
            smp,
            pos + j as u64,
            overrides,
            g_base.map(|gb| gb + j),
            miss_at,
        )?;
        dst.push(tok);
        cur = step_recurrent(cur, len, tok);
    }
    Ok(())
}

/// Verify post-stop KV length, page Wyhash, recurrent hash, imprint key, and
/// optional external drafter state.
pub fn expect_exact(
    snap: &Snapshot,
    context: &[u32],
    expected_kv_len: usize,
    check_drafter: bool,
) -> Result<(), GateError> {
    if snap.kv_len != expected_kv_len {
        return Err(GateError::KvLenMismatch);
    }
    let expected = &context[..expected_kv_len];
    if snap.kv_page_hash != kv_page_hash(expected) {
        return Err(GateError::KvPageHashMismatch);
    }
    if snap.recurrent_hash != recurrent_hash(expected) {
        return Err(GateError::RecurrentHashMismatch);
    }
    if snap.imprint_key != imprint_key(expected) {
        return Err(GateError::ImprintKeyMismatch);
    }
    if check_drafter {
        if snap.drafter_pos.ok_or(GateError::DrafterPosMismatch)? != expected_kv_len {
            return Err(GateError::DrafterPosMismatch);
        }
        if snap.drafter_hash.ok_or(GateError::DrafterHashMismatch)? != drafter_hash(expected) {
            return Err(GateError::DrafterHashMismatch);
        }
    }
    Ok(())
}

/// Shared feature-row table: the safe handoff used in place of upstream's
/// `@intFromPtr(l.history.items.ptr)` feature view. The target stores a copy
/// of the requested rows under a fresh handle returned in `Features.buffer`;
/// the external drafter consumes that handle in `absorb`.
#[derive(Clone, Default)]
pub struct FeatureLink {
    inner: Rc<RefCell<FeatureTable>>,
}

#[derive(Default)]
struct FeatureTable {
    next: u64,
    rows: HashMap<u64, Vec<u32>>,
}

impl FeatureLink {
    #[must_use]
    pub fn new() -> FeatureLink {
        FeatureLink::default()
    }

    fn put(&self, rows: &[u32]) -> u64 {
        let mut table = self.inner.borrow_mut();
        let handle = table.next;
        table.next += 1;
        table.rows.insert(handle, rows.to_vec());
        handle
    }

    fn take(&self, handle: u64) -> Option<Vec<u32>> {
        self.inner.borrow_mut().rows.remove(&handle)
    }
}

#[derive(Default)]
struct Lane {
    history: Vec<u32>,
    rec: u64,
    held: Vec<u32>,
    base: usize,
    rows: Vec<u32>,
    row_recs: Vec<u64>,
    last_width: usize,
}

impl Lane {
    fn new() -> Lane {
        Lane {
            rec: INIT_REC,
            ..Lane::default()
        }
    }
}

/// Stateful hybrid fake target tracking KV pages, recurrent checkpoints, and
/// release-time snapshots.
pub struct StopGateBackend {
    pub faults: Faults,
    pub overrides: Vec<Override>,
    pub miss_at: Option<usize>,
    lanes: HashMap<usize, Lane>,
    drawn: Vec<u32>,
    pub last_snapshot: Snapshot,
    features: FeatureLink,
}

impl Default for StopGateBackend {
    fn default() -> Self {
        StopGateBackend::new(Faults::default(), Vec::new(), None)
    }
}

impl StopGateBackend {
    #[must_use]
    pub fn new(faults: Faults, overrides: Vec<Override>, miss_at: Option<usize>) -> Self {
        StopGateBackend {
            faults,
            overrides,
            miss_at,
            lanes: HashMap::new(),
            drawn: Vec::new(),
            last_snapshot: Snapshot::default(),
            features: FeatureLink::new(),
        }
    }

    /// Wire this target and an external drafter to one feature-row table.
    #[must_use]
    pub fn with_features(mut self, features: FeatureLink) -> Self {
        self.features = features;
        self
    }

    #[must_use]
    pub fn feature_link(&self) -> FeatureLink {
        self.features.clone()
    }

    /// Take the snapshot captured by the last release, resetting the slot.
    pub fn take_snapshot(&mut self) -> Snapshot {
        std::mem::take(&mut self.last_snapshot)
    }

    fn prefill_impl(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        // SAFETY: `s` is a live, boxed stream under the crate invariants.
        let stream = unsafe { &mut *s };
        let mut lane = Lane::new();
        let mut start = 0usize;
        if !stream.reuse.saved.is_null() {
            // SAFETY: the reuse snapshot lives for the prompt pass (the test
            // keeps the previous turn's snapshot alive across this call).
            let snap = unsafe { &*(stream.reuse.saved as *const Snapshot) };
            start = stream.reuse.at as usize;
            let tokens = snap
                .kv_tokens
                .as_ref()
                .ok_or_else(|| Error::Backend("SnapshotTokensMissing".into()))?;
            lane.history.extend_from_slice(&tokens[..start]);
            lane.rec = snap.recurrent_hash;
            stream.cached = stream.reuse.at;
        }
        for (i, &tok) in stream.prompt()[start..].iter().enumerate() {
            lane.rec = step_recurrent(lane.rec, start + i, tok);
            lane.history.push(tok);
        }
        self.lanes.insert(s as usize, lane);
        Ok(())
    }

    fn first_impl(&mut self, s: *mut Stream<'_>, pos: u64) -> Result<u64, Error> {
        self.first_masked_impl(s, pos, &[])
    }

    fn first_masked_impl(
        &mut self,
        s: *mut Stream<'_>,
        pos: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        // SAFETY: `s` is a live stream under the crate invariants.
        let sampling = unsafe { (*s).sampling };
        let lane = self
            .lanes
            .get_mut(&(s as usize))
            .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
        let tok = draw_token(
            lane.rec,
            lane.history.len(),
            sampling,
            pos,
            &self.overrides,
            mask,
        )?;
        self.drawn.push(tok);
        Ok((self.drawn.len() - 1) as u64)
    }

    fn read_impl(&mut self, h: u64) -> Result<u32, Error> {
        Ok(self.drawn[h as usize])
    }

    fn verify_impl(
        &mut self,
        windows: &[Window<'_>],
        out: &mut [Verified<'_>],
    ) -> Result<(), Error> {
        let StopGateBackend {
            lanes,
            overrides,
            ..
        } = self;
        for (w, o) in windows.iter().zip(out.iter_mut()) {
            // SAFETY: the window's stream pointer is live under the crate invariants.
            let sampling = unsafe { (*w.stream).sampling };
            let l = lanes
                .get_mut(&(w.stream as usize))
                .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
            l.base = l.history.len();
            l.rows.clear();
            l.row_recs.clear();
            l.rows.push(w.pending);
            l.rows.extend_from_slice(&l.held[..w.held as usize]);
            l.rows.extend_from_slice(w.tokens);
            o.drafts.copy_from_slice(&l.rows[1..]);
            l.last_width = l.rows.len();
            let rows_len = l.rows.len();
            let words = if !w.masks.is_empty() {
                w.masks.len() / rows_len
            } else {
                0
            };
            let mut cur = l.rec;
            for r in 0..rows_len {
                let tok = l.rows[r];
                cur = step_recurrent(cur, l.base + r, tok);
                l.row_recs.push(cur);
                let mask = if words > 0 {
                    &w.masks[r * words..(r + 1) * words]
                } else {
                    &[]
                };
                o.sampled[r] = draw_token(
                    cur,
                    l.base + r + 1,
                    sampling,
                    w.positions[r],
                    overrides,
                    mask,
                )?;
            }
            l.history.extend_from_slice(&l.rows);
            l.rec = cur;
        }
        Ok(())
    }

    fn keep_impl(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        for (w, path) in windows.iter().zip(paths.iter()) {
            let Some(l) = self.lanes.get_mut(&(w.stream as usize)) else {
                continue;
            };
            l.history.truncate(l.base);
            let target_keep = if self.faults.off_by_one_kv {
                if path.len() < l.rows.len() {
                    path.len() + 1
                } else {
                    path.len() - 1
                }
            } else {
                path.len()
            };
            for i in 0..target_keep {
                let at = if i < path.len() {
                    path[i] as usize
                } else {
                    i
                };
                l.history.push(l.rows[at]);
            }
            l.rec = if self.faults.stale_recurrent {
                l.row_recs[l.rows.len() - 1]
            } else {
                l.row_recs[path[path.len() - 1] as usize]
            };
        }
        Ok(())
    }

    fn draft_impl(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        for r in requests {
            // SAFETY: the request's stream pointer is live under the crate invariants.
            let (sampling, grammar_on, prompt_len) = unsafe {
                let stream = &*r.stream;
                (
                    stream.sampling,
                    stream.grammar.is_some(),
                    stream.prompt_len,
                )
            };
            let l = self
                .lanes
                .get_mut(&(r.stream as usize))
                .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
            let rec = match r.rows {
                Some(path) => l.row_recs[path[path.len() - 1] as usize],
                None => l.rec,
            };
            let len = match r.rows {
                Some(path) => l.base + path.len(),
                None => l.history.len(),
            };
            let pending = match r.first {
                Some(Feed::Handle(h)) => self.drawn[h as usize],
                Some(Feed::Value(v)) => v,
                None => r.follow[r.follow.len() - 1],
            };
            fill_drafts(
                &mut l.held,
                rec,
                len,
                pending,
                r.position,
                r.depth,
                sampling,
                &self.overrides,
                if grammar_on { Some(prompt_len) } else { None },
                self.miss_at,
            )?;
        }
        Ok(())
    }

    fn features_impl(
        &mut self,
        s: *mut Stream<'_>,
        _taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        let l = self
            .lanes
            .get(&(s as usize))
            .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
        let start = start as usize;
        let count = count as usize;
        if start > l.history.len() || count > l.history.len() - start {
            return Err(Error::RowsNotHeld);
        }
        let handle = self.features.put(&l.history[start..start + count]);
        Ok(Features {
            space: Space::Host,
            dtype: Dtype::U32,
            buffer: handle,
            offset: 0,
            rows: count as u32,
            row_bytes: 4,
            device: 0,
            ready: None,
            normalized: None,
        })
    }

    fn held_drafts_impl(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        let Some(dst) = out.first_mut() else {
            return Ok(true);
        };
        let l = self
            .lanes
            .get(&(s as usize))
            .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
        if l.held.len() < dst.len() {
            return Err(Error::Backend("TooFewDrafts".into()));
        }
        dst.copy_from_slice(&l.held[..dst.len()]);
        Ok(true)
    }

    fn release_impl(&mut self, s: *mut Stream<'_>) {
        let Some(l) = self.lanes.remove(&(s as usize)) else {
            return;
        };
        if let Some(prev) = self.last_snapshot.kv_tokens.take() {
            drop(prev);
        }
        self.last_snapshot = Snapshot {
            kv_tokens: Some(l.history.clone()),
            kv_len: l.history.len(),
            kv_page_hash: kv_page_hash(&l.history),
            recurrent_hash: l.rec,
            imprint_key: imprint_key(&l.history),
            drafter_pos: None,
            drafter_hash: None,
            stop_round_width: l.last_width,
        };
    }
}

impl Backend for StopGateBackend {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.prefill_impl(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, pos: u64) -> Result<u64, Error> {
        self.first_impl(s, pos)
    }
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        pos: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.first_masked_impl(s, pos, mask)
    }
    fn queue(&mut self, _s: *mut Stream<'_>, _feed: Feed, _pos: u64) -> Result<u64, Error> {
        Err(Error::Backend("Unsupported".into()))
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.read_impl(handle)
    }
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.verify_impl(windows, out)
    }
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.keep_impl(windows, paths)
    }
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.draft_impl(requests)
    }
    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.features_impl(s, taps, start, count)
    }
    fn held_drafts(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        self.held_drafts_impl(s, out)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.release_impl(s);
    }
    fn has_first_masked(&self) -> bool {
        true
    }
    fn has_held(&self) -> bool {
        true
    }
    fn has_features(&self) -> bool {
        true
    }
    fn chunk_invariant(&self) -> bool {
        true
    }
    fn keep_full_lone(&self) -> bool {
        true
    }
}

impl Backend for Rc<RefCell<StopGateBackend>> {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.borrow_mut().prefill_impl(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, pos: u64) -> Result<u64, Error> {
        self.borrow_mut().first_impl(s, pos)
    }
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        pos: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.borrow_mut().first_masked_impl(s, pos, mask)
    }
    fn queue(&mut self, _s: *mut Stream<'_>, _feed: Feed, _pos: u64) -> Result<u64, Error> {
        Err(Error::Backend("Unsupported".into()))
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.borrow_mut().read_impl(handle)
    }
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.borrow_mut().verify_impl(windows, out)
    }
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.borrow_mut().keep_impl(windows, paths)
    }
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.borrow_mut().draft_impl(requests)
    }
    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.borrow_mut().features_impl(s, taps, start, count)
    }
    fn held_drafts(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        self.borrow_mut().held_drafts_impl(s, out)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.borrow_mut().release_impl(s);
    }
    fn has_first_masked(&self) -> bool {
        true
    }
    fn has_held(&self) -> bool {
        true
    }
    fn has_features(&self) -> bool {
        true
    }
    fn chunk_invariant(&self) -> bool {
        true
    }
    fn keep_full_lone(&self) -> bool {
        true
    }
}

/// External drafter tracking exact committed position and state hash with
/// optional unrolled-drafter fault.
pub struct GateDrafter {
    pub facts_: Facts<'static>,
    pub overrides: Vec<Override>,
    pub miss_at: Option<usize>,
    pub faults: Faults,
    lanes: HashMap<usize, [Vec<u32>; 2]>,
    pub last_pos: Option<usize>,
    pub last_hash: Option<u64>,
    features: FeatureLink,
}

const TAPS: [u32; 1] = [0];

impl GateDrafter {
    #[must_use]
    pub fn new(
        facts: Facts<'static>,
        overrides: Vec<Override>,
        miss_at: Option<usize>,
        faults: Faults,
    ) -> Self {
        GateDrafter {
            facts_: facts,
            overrides,
            miss_at,
            faults,
            lanes: HashMap::new(),
            last_pos: None,
            last_hash: None,
            features: FeatureLink::new(),
        }
    }

    /// Wire this drafter to the target's feature-row table.
    #[must_use]
    pub fn with_features(mut self, features: FeatureLink) -> Self {
        self.features = features;
        self
    }

    fn open_impl(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.lanes
            .insert(s as usize, [Vec::new(), Vec::new()]);
        Ok(())
    }

    fn absorb_impl(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        let features = self.features.clone();
        let faults = self.faults;
        for it in items {
            let rows = features
                .take(it.features.buffer)
                .ok_or_else(|| Error::Backend("UnknownFeature".into()))?;
            let l = self
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
            l[0].truncate(it.start as usize);
            l[0].extend_from_slice(&rows);
            if faults.unrolled_drafter && !it.prompt {
                l[0].push(99);
            }
        }
        Ok(())
    }

    fn hold_legacy_impl(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        for it in items {
            // SAFETY: the hold's stream pointer is live under the crate invariants.
            let (grammar_on, prompt_len) = unsafe {
                let stream = &*it.stream;
                (stream.grammar.is_some(), stream.prompt_len)
            };
            let l = self
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
            let (state, held) = l.split_at_mut(1);
            let rec = recurrent_hash(&state[0]);
            let len = state[0].len();
            // Drafter::Hold carries the crate-local sampling record; the gate's
            // helpers draw with the engine's re-exported record (same fields).
            let sampling = it.sampling.map(|s| Sampling {
                seed: s.seed,
                temperature: s.temperature,
                top_k: s.top_k,
                top_p: s.top_p,
                min_p: s.min_p,
            });
            fill_drafts(
                &mut held[0],
                rec,
                len,
                it.pending,
                it.position,
                it.depth,
                sampling,
                &self.overrides,
                if grammar_on { Some(prompt_len) } else { None },
                self.miss_at,
            )?;
        }
        Ok(())
    }

    fn held_impl(
        &mut self,
        streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        for (&s, dst) in streams.iter().zip(out.iter_mut()) {
            let l = self
                .lanes
                .get(&(s as usize))
                .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
            if l[1].len() < dst.len() {
                return Err(Error::Backend("TooFewDrafts".into()));
            }
            dst.copy_from_slice(&l[1][..dst.len()]);
        }
        Ok(())
    }

    fn release_impl(&mut self, s: *mut Stream<'_>) {
        let Some(l) = self.lanes.remove(&(s as usize)) else {
            return;
        };
        self.last_pos = Some(l[0].len());
        self.last_hash = Some(drafter_hash(&l[0]));
    }
}

impl Drafter for GateDrafter {
    fn taps(&self) -> &[u32] {
        &TAPS
    }
    fn facts(&self) -> Facts<'_> {
        self.facts_
    }
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.open_impl(s)
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.absorb_impl(items)
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.hold_legacy_impl(items)
    }
    fn held(
        &mut self,
        streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        self.held_impl(streams, out)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.release_impl(s);
    }
}

impl Drafter for Rc<RefCell<GateDrafter>> {
    fn taps(&self) -> &[u32] {
        &TAPS
    }
    fn facts(&self) -> Facts<'_> {
        self.borrow().facts_
    }
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.borrow_mut().open_impl(s)
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.borrow_mut().absorb_impl(items)
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.borrow_mut().hold_legacy_impl(items)
    }
    fn held(
        &mut self,
        streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        self.borrow_mut().held_impl(streams, out)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.borrow_mut().release_impl(s);
    }
}
