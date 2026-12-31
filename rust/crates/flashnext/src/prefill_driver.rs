//! Host driver walks of `zig/src/families/flashnext/prefill.zig` and
//! `prefill_test.zig`, without a device or lanes engine.
//!
//! The production `prefill::step` / `start` / `cancel` / `lone` driver is
//! generic over any backend in Zig (`anytype`). The Rust port keeps the same
//! cursor/chunk/mark/lookahead logic over a host `PromptHost` trait and a
//! test-only recording backend (`Fake`) that mirrors `prefill_test_engine.zig`
//! (history-dependent target tokens, owned head pairs, marks, image ownership,
//! chunk faults and the fill map). No GPU, no unsafe.
//!
//! Labelled adaptations:
//! - Zig's `lanes.Stream` pointer-keyed maps and `*Stream` hooks become owned
//!   `HostStream` values keyed by a small `uid`, and hooks are closures over
//!   the values they record. `State` keeps an owner id into `Fake::owner_data`
//!   instead of a raw pointer.
//! - `Fake::chunk_hook` is a plain `fn(&mut Fake)` and re-entrant stream
//!   insertions live in `Fake::extras`, so the map-rehash walk stays safe.
//! - `Fake::backend`/`callbacks` vtable plumbing is replaced by
//!   [`callbacks_whole`]/[`callbacks_one`] calling [`step`] directly; the
//!   macOS vtable walk (`prefill_test.zig:6`) and the engine/draft EOS walk
//!   (`prefill_test.zig:293`) are device/engine-bound gaps, and the
//!   allocator-failure walk (`prefill_test.zig:224`) stays excluded.
//! - Upstream's `s.fill_at.store(..., .monotonic)` is a plain `u32` host field.

use crate::prefill::beside_rows;

/// Upstream `marks.zig:16  MARKS` (used when a backend taps marks).
pub const MARKS: usize = 4;

/// The driver's refusals (upstream's inferred error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillError {
    PromptAlreadyStarted,
    PromptOutOfStep,
    ChunkOutOfStep,
    Cancelled,
    EmptyPrompt,
    LaneMemory,
    GpuFailed,
    MarkFailed,
    LostPromptLookahead,
    ImageFailed,
    SharedInputsOverwritten,
    PositionMismatch,
    WrongRecurrentRow,
    WrongImageOwner,
    WrongSession,
    HeadOutOfStep,
    PromptStateMismatch,
}

impl std::fmt::Display for PrefillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PrefillError::PromptAlreadyStarted => "PromptAlreadyStarted",
            PrefillError::PromptOutOfStep => "PromptOutOfStep",
            PrefillError::ChunkOutOfStep => "ChunkOutOfStep",
            PrefillError::Cancelled => "Cancelled",
            PrefillError::EmptyPrompt => "EmptyPrompt",
            PrefillError::LaneMemory => "LaneMemory",
            PrefillError::GpuFailed => "GpuFailed",
            PrefillError::MarkFailed => "MarkFailed",
            PrefillError::LostPromptLookahead => "LostPromptLookahead",
            PrefillError::ImageFailed => "ImageFailed",
            PrefillError::SharedInputsOverwritten => "SharedInputsOverwritten",
            PrefillError::PositionMismatch => "PositionMismatch",
            PrefillError::WrongRecurrentRow => "WrongRecurrentRow",
            PrefillError::WrongImageOwner => "WrongImageOwner",
            PrefillError::WrongSession => "WrongSession",
            PrefillError::HeadOutOfStep => "HeadOutOfStep",
            PrefillError::PromptStateMismatch => "PromptStateMismatch",
        })
    }
}

impl std::error::Error for PrefillError {}

/// A reused image's cache identity (`stream.Image` fields the driver sees).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostImage {
    pub hash: u64,
    pub at: u32,
    pub tokens: u32,
}

/// One prompt mark hook: `at` records a completed mark; `interrupted` records
/// a cancelled partial prefix, falling back to `at` when unset.
#[derive(Default)]
pub struct ReuseHook {
    pub at: Option<Box<dyn FnMut(u32)>>,
    pub interrupted: Option<Box<dyn FnMut(u32)>>,
}

impl ReuseHook {
    pub fn at(&mut self, at: u32) {
        if let Some(f) = self.at.as_mut() {
            f(at);
        }
    }

    pub fn interrupted(&mut self, at: u32) {
        match self.interrupted.as_mut() {
            Some(f) => f(at),
            None => self.at(at),
        }
    }
}

/// One filling prompt's host cursor (`prefill.zig:29 State`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub stream: usize,
    pub slot: usize,
    pub at: u32,
    pub next: usize,
    pub reuse_next: usize,
    /// Index into the backend's owned head data (`None` once completed).
    pub owner: Option<usize>,
    /// Steps this prompt took beside decoders.
    pub beside: u32,
}

/// The host stream fields the prompt driver and its backend touch.
pub struct HostStream {
    pub uid: usize,
    pub id: String,
    pub prompt: Vec<u32>,
    pub prompt_len: usize,
    pub max_new: u32,
    pub chunks: Vec<u32>,
    pub reuse_marks: Vec<u32>,
    pub reuse_hook: Option<ReuseHook>,
    pub reuse_saved: bool,
    pub reuse_at: u32,
    pub cached: u32,
    pub fill_at: u32,
    pub reuse_failed: bool,
    pub finished: bool,
    pub paused: bool,
    pub images: Vec<HostImage>,
    pub cancel_check: Option<Box<dyn FnMut() -> bool>>,
}

impl HostStream {
    pub fn new(uid: usize, id: &str, prompt: &[u32], max_new: u32) -> HostStream {
        HostStream {
            uid,
            id: id.to_owned(),
            prompt: prompt.to_vec(),
            prompt_len: prompt.len(),
            max_new,
            chunks: Vec::new(),
            reuse_marks: Vec::new(),
            reuse_hook: None,
            reuse_saved: false,
            reuse_at: 0,
            cached: 0,
            fill_at: 0,
            reuse_failed: false,
            finished: false,
            paused: false,
            images: Vec::new(),
            cancel_check: None,
        }
    }

    pub fn is_cancelled(&mut self) -> bool {
        match self.cancel_check.as_mut() {
            Some(check) => check(),
            None => false,
        }
    }

    /// Upstream `stream.zig:397  keepInterruptedPrefill`.
    pub fn keep_interrupted_prefill(&mut self, at: u32) {
        if at <= self.cached || at as usize >= self.prompt_len {
            return;
        }
        if let Some(hook) = self.reuse_hook.as_mut() {
            hook.interrupted(at);
        }
    }
}

/// What the prompt driver asks a host backend (the `anytype` backend in
/// `prefill.zig`).
pub trait PromptHost {
    fn filling_contains(&self, s: &HostStream) -> bool;
    fn filling_get(&self, s: &HostStream) -> Option<State>;
    fn filling_put(&mut self, s: &HostStream, st: State);
    fn filling_remove(&mut self, s: &HostStream);
    fn settle_prompt(&mut self, s: &HostStream) -> Result<(), PrefillError>;
    fn begin_prompt(
        &mut self,
        s: &mut HostStream,
        preferred: Option<usize>,
    ) -> Result<State, PrefillError>;
    fn prompt_rows(&self, at: u32, end: u32) -> u32;
    fn chunk_prompt(
        &mut self,
        s: &mut HostStream,
        slot: usize,
        at: u32,
        n: u32,
    ) -> Result<(), PrefillError>;
    fn finish_chunk(&mut self, s: &mut HostStream) -> Result<(), PrefillError>;
    fn mark_prompt(
        &mut self,
        s: &mut HostStream,
        at: u32,
        interrupted: bool,
    ) -> Result<(), PrefillError>;
    fn finish_prompt(&mut self, s: &mut HostStream) -> Result<(), PrefillError>;
    fn abort_prompt(&mut self, s: &mut HostStream);
    fn decoding(&self) -> bool;
    fn fill_grows(&self) -> bool;
    fn taps(&self) -> bool;
}

/// Reserve first, then transfer ownership (`prefill.zig:36 start`).
pub fn start<H: PromptHost + ?Sized>(
    h: &mut H,
    s: &mut HostStream,
    slot: Option<usize>,
) -> Result<(), PrefillError> {
    if h.filling_contains(s) {
        return Err(PrefillError::PromptAlreadyStarted);
    }
    if s.is_cancelled() {
        return Err(PrefillError::Cancelled);
    }
    h.settle_prompt(s)?;
    let begun = h.begin_prompt(s, slot)?;
    h.filling_put(s, begun);
    Ok(())
}

/// One prompt call (`prefill.zig:44 step`): `Ok(true)` when the prompt
/// completed, `Ok(false)` when rows remain.
pub fn step<H: PromptHost + ?Sized>(
    h: &mut H,
    s: &mut HostStream,
    max_rows: u32,
) -> Result<bool, PrefillError> {
    match step_inner(h, s, max_rows) {
        Ok(v) => Ok(v),
        Err(e) => {
            h.abort_prompt(s);
            Err(e)
        }
    }
}

fn step_inner<H: PromptHost + ?Sized>(
    h: &mut H,
    s: &mut HostStream,
    max_rows: u32,
) -> Result<bool, PrefillError> {
    if s.is_cancelled() {
        cancel(h, s)?;
        return Err(PrefillError::Cancelled);
    }
    if !h.filling_contains(s) {
        start(h, s, None)?;
    }
    let mut p = h.filling_get(s).ok_or(PrefillError::PromptOutOfStep)?;
    let prompt_len = s.prompt_len;
    if p.at as usize > prompt_len {
        return Err(PrefillError::PromptOutOfStep);
    }
    if (p.at as usize) < prompt_len {
        while p.next < s.chunks.len() && s.chunks[p.next] <= p.at {
            p.next += 1;
        }
        while p.reuse_next < s.reuse_marks.len() && s.reuse_marks[p.reuse_next] <= p.at {
            p.reuse_next += 1;
        }
        let mut end: u32 = prompt_len as u32;
        if p.next < s.chunks.len() {
            end = end.min(s.chunks[p.next]);
        }
        let past = if h.taps() { MARKS } else { 0 };
        if p.reuse_next + past < s.reuse_marks.len() {
            end = end.min(s.reuse_marks[p.reuse_next + past]);
        }
        if max_rows > 0 {
            end = end.min(p.at + max_rows.min(end - p.at));
        } else if h.decoding() {
            p.beside = p.beside.saturating_add(1);
            end = end.min(p.at + beside_rows(p.beside, h.fill_grows()).min(end - p.at));
        }
        let n = h.prompt_rows(p.at, end);
        if n == 0 || n > end - p.at {
            return Err(PrefillError::ChunkOutOfStep);
        }
        h.settle_prompt(s)?;
        h.chunk_prompt(s, p.slot, p.at, n)?;
        h.finish_chunk(s)?;
        p.at += n;
        // No map element pointer spans a chunk, image callback or mark hook
        // that could insert another fill.
        if !h.filling_contains(s) {
            return Err(PrefillError::PromptOutOfStep);
        }
        h.filling_put(s, p);
        s.fill_at = p.at;
        if s.reuse_marks.contains(&p.at) {
            h.mark_prompt(s, p.at, false)?;
        }
    }
    if (p.at as usize) < prompt_len {
        return Ok(false);
    }
    h.finish_prompt(s)?;
    h.filling_remove(s);
    Ok(true)
}

/// Retain only the completed prompt cursor while its recurrent and head state
/// still belong to this session (`prefill.zig:94 cancel`).
pub fn cancel<H: PromptHost + ?Sized>(h: &mut H, s: &mut HostStream) -> Result<(), PrefillError> {
    let Some(p) = h.filling_get(s) else {
        return Ok(());
    };
    if p.at <= s.cached || p.at as usize >= s.prompt_len {
        return Ok(());
    }
    if !s.chunks.contains(&p.at) {
        return Ok(());
    }
    h.settle_prompt(s)?;
    h.mark_prompt(s, p.at, true)
}

/// Complete a lone prompt through the shared host (`prefill.zig:107 lone`).
pub fn lone<H: PromptHost + ?Sized>(
    h: &mut H,
    s: &mut HostStream,
    mut yield_hook: Option<&mut dyn FnMut() -> bool>,
) -> Result<bool, PrefillError> {
    start(h, s, Some(0))?;
    while !step(h, s, 0)? {
        if let Some(y) = yield_hook.as_mut() {
            if y() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The vtable's `prefill` (`prefill.zig:132 whole`).
pub fn callbacks_whole<H: PromptHost + ?Sized>(
    h: &mut H,
    s: &mut HostStream,
) -> Result<(), PrefillError> {
    while !step(h, s, 0)? {}
    Ok(())
}

/// The vtable's `prefill_step` (`prefill.zig:138 one`).
pub fn callbacks_one<H: PromptHost + ?Sized>(
    h: &mut H,
    s: &mut HostStream,
    max_rows: u32,
) -> Result<bool, PrefillError> {
    step(h, s, max_rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefill::piece;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    /// Upstream `prefill_test_engine.zig:8 mix`.
    fn mix(h: u64, value: u64) -> u64 {
        h.wrapping_mul(0x100000001b3)
            .wrapping_add(value)
            .wrapping_add(1)
    }

    /// Upstream `prefill_test_engine.zig:17 imageHash`.
    pub fn image_hash(images: &[HostImage]) -> u64 {
        let mut h: u64 = 0;
        for image in images {
            h = mix(
                mix(mix(h, image.hash), image.at as u64),
                image.tokens as u64,
            );
        }
        h
    }

    /// Upstream `prefill_test_engine.zig:23 reference`.
    pub fn reference(prompt: &[u32]) -> Summary {
        reference_images(prompt, &[])
    }

    /// Upstream `prefill_test_engine.zig:27 referenceImages`.
    pub fn reference_images(prompt: &[u32], images: &[HostImage]) -> Summary {
        let mut h = image_hash(images);
        let mut head: u64 = 0;
        for (row, &token) in prompt.iter().enumerate() {
            h = mix(h, token as u64);
            if row + 1 < prompt.len() {
                head = mix(mix(head, h), prompt[row + 1] as u64);
            }
        }
        Summary {
            hash: h,
            head,
            last: h,
            pairs: prompt.len() - 1,
            image_hash: image_hash(images),
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Pair {
        row: usize,
        hidden: u64,
        token: u32,
    }

    struct Owner {
        pairs: Vec<Pair>,
        hash: u64,
        last: u64,
        normalized: bool,
        image_hash: u64,
    }

    /// Upstream `prefill_test_engine.zig:15 Summary`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Summary {
        hash: u64,
        head: u64,
        last: u64,
        pairs: usize,
        image_hash: u64,
    }

    struct Lane {
        history: Vec<u32>,
    }

    /// The recording host backend (`prefill_test_engine.zig:34 Fake`).
    struct Fake {
        filling: HashMap<usize, State>,
        lanes: HashMap<usize, Lane>,
        complete: HashMap<usize, Summary>,
        owner_data: HashMap<usize, Owner>,
        next_owner: usize,
        calls: Vec<(u32, u32)>,
        fill_grows: bool,
        taps: bool,
        begins: usize,
        ends: usize,
        owners: usize,
        freed: usize,
        max_slots: usize,
        restored_at: u32,
        decode_shrink: bool,
        fail_image: bool,
        fail_chunk: bool,
        fail_completion: bool,
        fail_mark: bool,
        drop_lookahead: bool,
        pending: bool,
        shared_owner: Option<usize>,
        deferred_owner: Option<usize>,
        bound: Option<usize>,
        extras: Vec<HostStream>,
        insert_failed: Option<PrefillError>,
        chunk_hook: Option<fn(&mut Fake)>,
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                filling: HashMap::new(),
                lanes: HashMap::new(),
                complete: HashMap::new(),
                owner_data: HashMap::new(),
                next_owner: 0,
                calls: Vec::new(),
                fill_grows: false,
                taps: false,
                begins: 0,
                ends: 0,
                owners: 0,
                freed: 0,
                max_slots: 4,
                restored_at: 0,
                decode_shrink: true,
                fail_image: false,
                fail_chunk: false,
                fail_completion: false,
                fail_mark: false,
                drop_lookahead: false,
                pending: false,
                shared_owner: None,
                deferred_owner: None,
                bound: None,
                extras: Vec::new(),
                insert_failed: None,
                chunk_hook: None,
            }
        }

        fn owner(&self, s: &HostStream) -> &Owner {
            let oid = self
                .filling
                .get(&s.uid)
                .and_then(|p| p.owner)
                .expect("owner");
            &self.owner_data[&oid]
        }

        fn owner_mut(&mut self, s: &HostStream) -> &mut Owner {
            let oid = self
                .filling
                .get(&s.uid)
                .and_then(|p| p.owner)
                .expect("owner");
            self.owner_data.get_mut(&oid).expect("owner data")
        }

        fn drop_owner(&mut self, oid: usize) {
            if let Some(mut o) = self.owner_data.remove(&oid) {
                o.pairs.clear();
                self.freed += 1;
            }
        }
    }

    impl PromptHost for Fake {
        fn filling_contains(&self, s: &HostStream) -> bool {
            self.filling.contains_key(&s.uid)
        }

        fn filling_get(&self, s: &HostStream) -> Option<State> {
            self.filling.get(&s.uid).copied()
        }

        fn filling_put(&mut self, s: &HostStream, st: State) {
            self.filling.insert(s.uid, st);
        }

        fn filling_remove(&mut self, s: &HostStream) {
            self.filling.remove(&s.uid);
        }

        fn settle_prompt(&mut self, _s: &HostStream) -> Result<(), PrefillError> {
            if self.pending {
                if self.shared_owner != self.deferred_owner {
                    return Err(PrefillError::SharedInputsOverwritten);
                }
                self.pending = false;
            }
            Ok(())
        }

        fn begin_prompt(
            &mut self,
            s: &mut HostStream,
            preferred: Option<usize>,
        ) -> Result<State, PrefillError> {
            if self.lanes.contains_key(&s.uid) {
                return Err(PrefillError::PromptAlreadyStarted);
            }
            if self.lanes.len() >= self.max_slots {
                return Err(PrefillError::LaneMemory);
            }
            if s.prompt_len == 0 {
                return Err(PrefillError::EmptyPrompt);
            }
            self.begins += 1;
            let oid = self.next_owner;
            self.next_owner += 1;
            self.owner_data.insert(
                oid,
                Owner {
                    pairs: Vec::new(),
                    hash: image_hash(&s.images),
                    last: 0,
                    normalized: true,
                    image_hash: image_hash(&s.images),
                },
            );
            self.lanes.insert(
                s.uid,
                Lane {
                    history: Vec::new(),
                },
            );
            if self.fail_image && !s.images.is_empty() {
                self.lanes.remove(&s.uid);
                self.owner_data.remove(&oid);
                return Err(PrefillError::ImageFailed);
            }
            let asked = if s.reuse_saved {
                s.reuse_at
            } else {
                self.restored_at
            };
            let at = if (asked as usize) < s.prompt_len {
                asked
            } else {
                0
            };
            if asked as usize >= s.prompt_len {
                s.reuse_failed = true;
            }
            let mut pairs = Vec::new();
            {
                let lane = self.lanes.get_mut(&s.uid).expect("lane");
                lane.history.extend_from_slice(&s.prompt[..at as usize]);
            }
            let mut hash = image_hash(&s.images);
            for row in 0..at as usize {
                let token = s.prompt[row];
                hash = mix(hash, token as u64);
                pairs.push(Pair {
                    row,
                    hidden: hash,
                    token: s.prompt[row + 1],
                });
            }
            if let Some(o) = self.owner_data.get_mut(&oid) {
                o.hash = hash;
                o.pairs = pairs;
            }
            s.cached = at;
            s.fill_at = at;
            self.owners += 1;
            Ok(State {
                stream: s.uid,
                slot: preferred.unwrap_or(self.lanes.len() - 1),
                at,
                next: 0,
                reuse_next: 0,
                owner: Some(oid),
                beside: 0,
            })
        }

        fn prompt_rows(&self, at: u32, end: u32) -> u32 {
            (end - at).min(1024)
        }

        fn chunk_prompt(
            &mut self,
            s: &mut HostStream,
            _slot: usize,
            at: u32,
            n: u32,
        ) -> Result<(), PrefillError> {
            if self.pending {
                return Err(PrefillError::SharedInputsOverwritten);
            }
            if self.fail_chunk {
                return Err(PrefillError::GpuFailed);
            }
            if self
                .lanes
                .get(&s.uid)
                .is_none_or(|l| l.history.len() != at as usize)
            {
                return Err(PrefillError::PositionMismatch);
            }
            if !self.owner(s).normalized {
                return Err(PrefillError::WrongRecurrentRow);
            }
            if self.owner(s).image_hash != image_hash(&s.images) {
                return Err(PrefillError::WrongImageOwner);
            }
            self.shared_owner = Some(s.uid);
            self.bound = Some(s.uid);
            self.owner_mut(s).normalized = false;
            {
                let history = &mut self.lanes.get_mut(&s.uid).expect("lane").history;
                history.extend_from_slice(&s.prompt[at as usize..][..n as usize]);
            }
            self.calls.push((at, n));
            let parts: usize = if n > 1 { 2 } else { 1 };
            for k in 0..parts {
                let span = piece(at as usize, n as usize, parts, k, s.prompt_len)
                    .map_err(|_| PrefillError::ChunkOutOfStep)?;
                for j in 0..span.rows {
                    let row = span.start + j;
                    let token = s.prompt[row];
                    let paired = j < span.head_rows;
                    let drop_lookahead = self.drop_lookahead;
                    let owner = self.owner_mut(s);
                    owner.hash = mix(owner.hash, token as u64);
                    if paired && !(drop_lookahead && j + 1 == span.rows) {
                        let hidden = owner.hash;
                        owner.pairs.push(Pair {
                            row,
                            hidden,
                            token: s.prompt[row + 1],
                        });
                    }
                }
                if span.final_ {
                    let owner = self.owner_mut(s);
                    owner.last = owner.hash;
                }
            }
            if let Some(hook) = self.chunk_hook {
                hook(self);
            }
            Ok(())
        }

        fn finish_chunk(&mut self, s: &mut HostStream) -> Result<(), PrefillError> {
            if self.fail_completion {
                return Err(PrefillError::GpuFailed);
            }
            if self.bound != Some(s.uid) {
                return Err(PrefillError::WrongSession);
            }
            let end = self.lanes.get(&s.uid).map_or(0, |l| l.history.len());
            let prompt_len = s.prompt_len;
            let owner = self.owner_mut(s);
            if owner.pairs.len() != end.min(prompt_len.saturating_sub(1)) {
                return Err(PrefillError::LostPromptLookahead);
            }
            owner.normalized = true;
            Ok(())
        }

        fn mark_prompt(
            &mut self,
            s: &mut HostStream,
            at: u32,
            interrupted: bool,
        ) -> Result<(), PrefillError> {
            if interrupted {
                self.bound = Some(s.uid);
            }
            if self.fail_mark {
                return Err(PrefillError::MarkFailed);
            }
            if self.bound != Some(s.uid) || !self.owner(s).normalized {
                return Err(PrefillError::WrongSession);
            }
            if self
                .lanes
                .get(&s.uid)
                .map_or(usize::MAX, |l| l.history.len())
                != at as usize
            {
                return Err(PrefillError::PositionMismatch);
            }
            if interrupted {
                s.keep_interrupted_prefill(at);
            } else if let Some(hook) = s.reuse_hook.as_mut() {
                hook.at(at);
            }
            Ok(())
        }

        fn finish_prompt(&mut self, s: &mut HostStream) -> Result<(), PrefillError> {
            let oid = self
                .filling
                .get(&s.uid)
                .and_then(|p| p.owner)
                .ok_or(PrefillError::WrongRecurrentRow)?;
            let result = {
                let o = self.owner_data.get(&oid).expect("owner");
                if !o.normalized {
                    return Err(PrefillError::WrongRecurrentRow);
                }
                let mut head: u64 = 0;
                for (row, pair) in o.pairs.iter().enumerate() {
                    if row != pair.row {
                        return Err(PrefillError::HeadOutOfStep);
                    }
                    head = mix(mix(head, pair.hidden), pair.token as u64);
                }
                Summary {
                    hash: o.hash,
                    head,
                    last: o.last,
                    pairs: o.pairs.len(),
                    image_hash: o.image_hash,
                }
            };
            let want = reference_images(&s.prompt, &s.images);
            if want != result {
                return Err(PrefillError::PromptStateMismatch);
            }
            self.complete.insert(s.uid, result);
            if let Some(p) = self.filling.get_mut(&s.uid) {
                p.owner = None;
            }
            self.drop_owner(oid);
            self.ends += 1;
            Ok(())
        }

        fn abort_prompt(&mut self, s: &mut HostStream) {
            if let Some(p) = self.filling.remove(&s.uid)
                && let Some(oid) = p.owner
            {
                self.drop_owner(oid);
            }
            self.lanes.remove(&s.uid);
        }

        fn decoding(&self) -> bool {
            self.decode_shrink && self.lanes.keys().any(|uid| !self.filling.contains_key(uid))
        }

        fn fill_grows(&self) -> bool {
            self.fill_grows
        }

        fn taps(&self) -> bool {
            self.taps
        }
    }

    fn stream(tokens: &[u32], uid: usize, id: &str) -> HostStream {
        HostStream::new(uid, id, tokens, 4)
    }

    /// Mirrors `prefill_test.zig:30  test "flashnext prefill: independent cursors retain restored prefixes, marks and prompt head state"`.
    #[test]
    fn independent_cursors_retain_restored_prefixes_marks_and_prompt_head_state() {
        let mut f = Fake::new();
        f.restored_at = 3;
        let tokens = [2u32, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5, 2];
        let mut one = stream(&tokens, 1, "a");
        let mut two = stream(&tokens, 2, "b");
        one.chunks = vec![5, 9, 16];
        two.chunks = vec![2, 7, 10];
        let seen = Rc::new(RefCell::new(Vec::<u32>::new()));
        let seen_hook = seen.clone();
        one.reuse_marks = vec![7, 16];
        one.reuse_hook = Some(ReuseHook {
            at: Some(Box::new(move |at| seen_hook.borrow_mut().push(at))),
            interrupted: None,
        });
        assert!(!step(&mut f, &mut one, 0).unwrap());
        assert_eq!(one.cached, 3);
        assert_eq!(one.fill_at, 5);
        f.restored_at = 0;
        assert!(!step(&mut f, &mut two, 0).unwrap());
        assert_eq!(two.fill_at, 2);
        let mut done_one = false;
        let mut done_two = false;
        while !done_one || !done_two {
            if !done_one {
                done_one = step(&mut f, &mut one, 0).unwrap();
            }
            if !done_two {
                done_two = step(&mut f, &mut two, 0).unwrap();
            }
        }
        assert_eq!(&seen.borrow()[..], &[7, 16]);
        assert_eq!(f.complete.get(&one.uid).unwrap(), &reference(&tokens));
        assert_eq!(f.complete.get(&one.uid), f.complete.get(&two.uid));
        assert_eq!(one.cached, 3);
        assert_eq!(f.begins, 2);
        assert_eq!(f.ends, 2);
        assert_eq!(f.owners, f.freed);
    }

    /// Mirrors `prefill_test.zig:70  test "flashnext prefill: whole and stepped drivers retain P minus one heads at every odd seam"`.
    #[test]
    fn whole_and_stepped_drivers_retain_p_minus_one_heads_at_every_odd_seam() {
        let tokens: Vec<u32> = (0..257).map(|i| (i % 97) as u32).collect();
        for n in [1usize, 2, 3, 17, 31, 32, 33, 65, 257] {
            let mut f = Fake::new();
            let mut one = stream(&tokens[..n], 1, "whole");
            let mut two = stream(&tokens[..n], 2, "pieces");
            two.chunks = vec![1, 7, 17, 32, 64, 256];
            callbacks_whole(&mut f, &mut one).unwrap();
            while !callbacks_one(&mut f, &mut two, 0).unwrap() {}
            assert_eq!(f.complete.get(&one.uid), f.complete.get(&two.uid));
            assert_eq!(f.complete.get(&two.uid).unwrap().pairs, n - 1);
            assert_eq!(two.cached, 0);
            assert_eq!(two.fill_at, n as u32);
            assert_eq!(f.owners, f.freed);
        }
    }

    /// Mirrors `prefill_test.zig:93  test "flashnext prefill: failed chunks, completion and cache marks never publish later progress"`.
    #[test]
    fn failed_chunks_completion_and_cache_marks_never_publish_later_progress() {
        let tokens = [7u32; 65];
        for fault in 0..4 {
            let mut f = Fake::new();
            let mut s = stream(&tokens, 1, "fault");
            s.chunks = vec![17, 33];
            s.reuse_marks = vec![33];
            assert!(!step(&mut f, &mut s, 0).unwrap());
            assert_eq!(s.fill_at, 17);
            match fault {
                0 => f.fail_chunk = true,
                1 => f.fail_completion = true,
                2 => f.fail_mark = true,
                _ => f.drop_lookahead = true,
            }
            if fault == 2 {
                assert!(matches!(
                    step(&mut f, &mut s, 0),
                    Err(PrefillError::MarkFailed)
                ));
                assert_eq!(s.fill_at, 33);
            } else if fault == 3 {
                assert!(matches!(
                    step(&mut f, &mut s, 0),
                    Err(PrefillError::LostPromptLookahead)
                ));
                assert_eq!(s.fill_at, 17);
            } else {
                assert!(matches!(
                    step(&mut f, &mut s, 0),
                    Err(PrefillError::GpuFailed)
                ));
                assert_eq!(s.fill_at, 17);
            }
            assert_eq!(f.filling.len(), 0);
            assert_eq!(f.lanes.len(), 0);
            assert_eq!(f.owners, f.freed);
        }
    }

    /// Mirrors `prefill_test.zig:132  test "flashnext prefill: a lane-memory retry and stale prefix do not reset another filling stream"`.
    #[test]
    fn a_lane_memory_retry_and_stale_prefix_do_not_reset_another_filling_stream() {
        let mut f = Fake::new();
        f.max_slots = 1;
        let tokens = [3u32; 33];
        let mut first = stream(&tokens, 1, "first");
        first.chunks = vec![17];
        let mut second = stream(&tokens, 2, "second");
        assert!(!step(&mut f, &mut first, 0).unwrap());
        assert!(matches!(
            step(&mut f, &mut second, 0),
            Err(PrefillError::LaneMemory)
        ));
        assert_eq!(first.fill_at, 17);
        while !step(&mut f, &mut first, 0).unwrap() {}
        f.abort_prompt(&mut first);
        f.restored_at = 99;
        while !step(&mut f, &mut second, 0).unwrap() {}
        assert!(second.reuse_failed);
        assert_eq!(second.cached, 0);
        assert_eq!(f.complete.get(&second.uid).unwrap(), &reference(&tokens));
        assert_eq!(f.owners, f.freed);
    }

    /// Mirrors `prefill_test.zig:155  test "flashnext prefill: cancellation at every seam frees its owner without affecting another fill"`.
    #[test]
    fn cancellation_at_every_seam_frees_its_owner_without_affecting_another_fill() {
        let tokens = [5u32; 33];
        for seam in 0..4 {
            let mut f = Fake::new();
            let stopped = Rc::new(RefCell::new(false));
            let mut s = stream(&tokens, 1, "cancelled");
            s.chunks = vec![1, 7, 17, 32];
            let stop_flag = stopped.clone();
            s.cancel_check = Some(Box::new(move || *stop_flag.borrow()));
            let kept_at = Rc::new(RefCell::new(None::<u32>));
            let normal = Rc::new(RefCell::new(0usize));
            let normal_hook = normal.clone();
            let kept_at_interrupted = kept_at.clone();
            s.reuse_hook = Some(ReuseHook {
                at: Some(Box::new(move |_at| {
                    *normal_hook.borrow_mut() += 1;
                })),
                interrupted: Some(Box::new(move |at| {
                    *kept_at_interrupted.borrow_mut() = Some(at);
                })),
            });
            let mut other = stream(&tokens, 2, "survivor");
            other.chunks = vec![17];
            assert!(!step(&mut f, &mut other, 0).unwrap());
            for _ in 0..seam {
                assert!(!step(&mut f, &mut s, 0).unwrap());
            }
            let before = s.fill_at;
            *stopped.borrow_mut() = true;
            assert!(matches!(
                step(&mut f, &mut s, 0),
                Err(PrefillError::Cancelled)
            ));
            assert_eq!(
                *kept_at.borrow(),
                if before == 0 { None } else { Some(before) }
            );
            assert_eq!(*normal.borrow(), 0);
            assert_eq!(s.fill_at, before);
            assert_eq!(other.fill_at, 17);
            assert!(!f.filling.contains_key(&s.uid));
            while !step(&mut f, &mut other, 0).unwrap() {}
            assert_eq!(f.complete.get(&other.uid).unwrap(), &reference(&tokens));
            assert_eq!(f.owners, f.freed);
        }
    }

    /// Mirrors `prefill_test.zig:246  test "flashnext prefill: a failed image owner leaves the other prompt rows alive across yields"`.
    #[test]
    fn a_failed_image_owner_leaves_the_other_prompt_rows_alive_across_yields() {
        let mut f = Fake::new();
        let tokens = [5u32; 33];
        let images_a = [HostImage {
            hash: 111,
            at: 0,
            tokens: 1,
        }];
        let images_b = [HostImage {
            hash: 222,
            at: 0,
            tokens: 1,
        }];
        let mut first = stream(&tokens, 1, "image-a");
        let mut second = stream(&tokens, 2, "image-b");
        first.images = images_a.to_vec();
        second.images = images_b.to_vec();
        first.chunks = vec![1, 17];
        second.chunks = vec![17];
        assert!(!step(&mut f, &mut first, 0).unwrap());
        let owned = f.filling.get(&first.uid).unwrap().owner;
        f.fail_image = true;
        assert!(matches!(
            step(&mut f, &mut second, 0),
            Err(PrefillError::ImageFailed)
        ));
        assert_eq!(f.filling.get(&first.uid).unwrap().owner, owned);
        assert_eq!(first.fill_at, 1);
        f.fail_image = false;
        while !step(&mut f, &mut second, 0).unwrap() {}
        while !step(&mut f, &mut first, 0).unwrap() {}
        assert_eq!(
            f.complete.get(&first.uid).unwrap(),
            &reference_images(&tokens, &images_a)
        );
        assert_eq!(
            f.complete.get(&second.uid).unwrap(),
            &reference_images(&tokens, &images_b)
        );
        assert_ne!(
            f.complete.get(&first.uid).unwrap().hash,
            f.complete.get(&second.uid).unwrap().hash
        );
        assert_eq!(f.owners, f.freed);
    }

    fn insert_hook(f: &mut Fake) {
        f.chunk_hook = None;
        let mut extras = std::mem::take(&mut f.extras);
        for other in &mut extras {
            if let Err(e) = start(f, other, None) {
                f.insert_failed = Some(e);
                break;
            }
        }
        f.extras = extras;
    }

    /// Mirrors `prefill_test.zig:273  test "flashnext prefill: callback insertions can rehash the fill map without losing the active cursor"`.
    #[test]
    fn callback_insertions_can_rehash_the_fill_map_without_losing_the_active_cursor() {
        let mut f = Fake::new();
        f.max_slots = 64;
        let tokens = [9u32; 33];
        let mut first = stream(&tokens, 1, "active");
        first.chunks = vec![17];
        let mut extras: Vec<HostStream> = (0..32)
            .map(|i| stream(&tokens, 2 + i, "inserted"))
            .collect();
        f.extras = std::mem::take(&mut extras);
        f.chunk_hook = Some(insert_hook);
        assert!(!step(&mut f, &mut first, 0).unwrap());
        assert!(f.insert_failed.is_none());
        assert_eq!(f.filling.get(&first.uid).unwrap().at, 17);
        assert_eq!(f.filling.len(), 33);
        while !step(&mut f, &mut first, 0).unwrap() {}
        assert_eq!(f.complete.get(&first.uid).unwrap(), &reference(&tokens));
        let mut extras = std::mem::take(&mut f.extras);
        for other in &mut extras {
            f.abort_prompt(other);
        }
        f.extras = extras;
        assert_eq!(f.owners, f.freed);
    }

    /// Mirrors `prefill.zig:154  test "flashnext prefill: cancellation preserves the last canonical mark instead of saving an unusable cut"`.
    #[test]
    fn cancellation_preserves_the_last_canonical_mark_instead_of_saving_an_unusable_cut() {
        let mut f = Fake::new();
        let ids = [7u32; 13];
        let mut s = stream(&ids, 1, "canonical-cancel");
        s.chunks = vec![4, 8, 12];
        s.reuse_marks = vec![4];
        let kept = Rc::new(RefCell::new(0u32));
        let kept_at = kept.clone();
        let kept_interrupted = kept.clone();
        s.reuse_hook = Some(ReuseHook {
            at: Some(Box::new(move |at| *kept_at.borrow_mut() = at)),
            interrupted: Some(Box::new(move |at| *kept_interrupted.borrow_mut() = at)),
        });
        for _ in 0..5 {
            assert!(!step(&mut f, &mut s, 1).unwrap());
        }
        assert_eq!(*kept.borrow(), 4);
        s.cancel_check = Some(Box::new(|| true));
        assert!(matches!(
            step(&mut f, &mut s, 1),
            Err(PrefillError::Cancelled)
        ));
        assert_eq!(*kept.borrow(), 4);
        assert!(!f.filling.contains_key(&s.uid));
    }

    /// Mirrors `prefill.zig:180  test "flashnext prefill: a backend that taps marks runs a call past up to MARKS of them; one that does not ends it there"`.
    #[test]
    fn a_backend_that_taps_marks_runs_a_call_past_up_to_marks_of_them_and_one_that_does_not_ends_it_there()
     {
        let ids = [7u32; 13];
        type TapCase = (bool, Vec<u32>, Vec<(u32, u32)>, Vec<u32>);
        let cases: [TapCase; 3] = [
            (false, vec![4, 9], vec![(0, 4), (4, 5), (9, 4)], vec![4, 9]),
            (true, vec![4, 9], vec![(0, 13)], vec![]),
            (true, vec![1, 2, 3, 4, 5, 6], vec![(0, 5), (5, 8)], vec![5]),
        ];
        for (taps, marks, want_calls, want_marks) in cases {
            let mut f = Fake::new();
            f.taps = taps;
            let mut s = stream(&ids, 1, "taps");
            s.reuse_marks = marks;
            let kept = Rc::new(RefCell::new(Vec::<u32>::new()));
            let kept_at = kept.clone();
            let kept_interrupted = kept.clone();
            s.reuse_hook = Some(ReuseHook {
                at: Some(Box::new(move |at| kept_at.borrow_mut().push(at))),
                interrupted: Some(Box::new(move |at| kept_interrupted.borrow_mut().push(at))),
            });
            while !step(&mut f, &mut s, 0).unwrap() {}
            assert_eq!(f.calls, want_calls);
            assert_eq!(*kept.borrow(), want_marks);
        }
    }
}
