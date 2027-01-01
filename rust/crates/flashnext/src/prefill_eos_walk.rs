//! FlashNext prompt-fill lanes-engine walk: partial prompt calls neither draw
//! nor draft, and a max-one or EOS stream opens only after its final chunk.
//!
//! Port of the one remaining host-safe walk of
//! `zig/src/families/flashnext/prefill_test.zig:283` (the tenth and last
//! declaration in that file; the macOS vtable check at `:5` and the
//! allocator-failure sweep at `:207` stay excluded). The production driver is
//! `crate::prefill_driver`; this test-only module builds the upstream
//! `prefill_test_engine.zig` `Fake` bridge over the real host
//! `tensorfold_lanes::Engine::fill_stream` and a real `tensorfold_lanes::fake::Fake`
//! target for the first-token draw, draft request and release.
//!
//! Labelled adaptations:
//! - Zig's `Fake.backend()` copies the target vtable and replaces `prefill` /
//!   `prefill_step` / `cancel_prefill` / `release` with closures over the same
//!   pointer. Rust's `Backend` is a trait, so [`FlashBackend`] wraps
//!   `lanes::fake::Fake` and forwards its draw/draft/verify slots while
//!   routing the prompt callbacks through `prefill_driver::{callbacks_whole,
//!   callbacks_one, cancel}`.
//! - Zig keeps the fill cursor on `lanes.Stream` itself; [`Host`] keeps the
//!   corresponding [`HostStream`] keyed by the stream pointer address and
//!   mirrors the driver's `fill_at` onto `Stream::fill_at`.
//! - Completing the prompt seeds the wrapped fake target's lane with the
//!   prompt through `lanes::fake::Fake::prefill` (the target's own prompt fill
//!   is the only way its private history grows), then the engine's ordinary
//!   `first` draw/draft/commit path runs unchanged.
//! - `Engine::fill_stream` is an `unsafe` API of `lanes` under that crate's
//!   stream-ownership invariants; the test calls it only with a live boxed
//!   `Stream` it owns (no production `unsafe`, no GPU, no threads).

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{Backend, DraftRequest, Feed, FixedClock, Verified, Window};
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake;
use tensorfold_lanes::stream::{Spec, Stream};

use crate::prefill_driver::{
    HostStream, PrefillError, PromptHost, State, callbacks_one, callbacks_whole, cancel,
};

/// Upstream `prefill_test.zig:284` prompt tokens.
const TOKENS: [u32; 7] = [1, 4, 1, 5, 9, 2, 6];

/// Upstream `prefill_test_engine.zig:34 Fake` reduced to the state this walk
/// observes (owned heads, the fill cursor's lane history, and its counters).
struct Host {
    inner: fake::Fake,
    /// The driver's host streams keyed by their `Stream` address.
    streams: HashMap<usize, HostStream>,
    filling: HashMap<usize, State>,
    /// Per-stream history as `chunk_prompt` appends it
    /// (`prefill_test_engine.zig:159` `target.lanes` history).
    lanes: HashMap<usize, Vec<u32>>,
    /// Owned head rows by owner id; only normalization is read here.
    owners: HashMap<usize, bool>,
    next_owner: usize,
    /// The stream whose chunks last ran (`Fake.bound`).
    bound: Option<usize>,
    begins: usize,
    ends: usize,
    owner_count: usize,
    freed: usize,
    calls: Vec<(u32, u32)>,
}

impl Host {
    fn new() -> Host {
        Host {
            inner: fake::Fake::new(),
            streams: HashMap::new(),
            filling: HashMap::new(),
            lanes: HashMap::new(),
            owners: HashMap::new(),
            next_owner: 0,
            bound: None,
            begins: 0,
            ends: 0,
            owner_count: 0,
            freed: 0,
            calls: Vec::new(),
        }
    }

    /// The `HostStream` for a live engine stream, created on first touch
    /// with the prompt, chunks and max-new copied from it.
    fn take_host(&mut self, raw: *mut Stream<'_>) -> (usize, HostStream) {
        let key = raw as usize;
        if let Some(hs) = self.streams.remove(&key) {
            return (key, hs);
        }
        // Safety: the engine hands this backend a live boxed stream.
        let (id, prompt, max_new, chunks) = unsafe {
            let s = &*raw;
            (
                s.id.to_owned(),
                s.prompt().to_vec(),
                s.max_new,
                s.chunks.to_vec(),
            )
        };
        let mut hs = HostStream::new(key, &id, &prompt, max_new);
        hs.chunks = chunks;
        (key, hs)
    }

    fn put_host(&mut self, key: usize, hs: HostStream) {
        self.streams.insert(key, hs);
    }

    fn abort_uid(&mut self, uid: usize) {
        if let Some(p) = self.filling.remove(&uid)
            && let Some(oid) = p.owner
        {
            self.owners.remove(&oid);
            self.freed += 1;
        }
        self.lanes.remove(&uid);
    }

    fn check_owner(&self, s: &HostStream) -> Result<usize, PrefillError> {
        let oid = self
            .filling
            .get(&s.uid)
            .and_then(|p| p.owner)
            .ok_or(PrefillError::WrongRecurrentRow)?;
        if !self.owners.get(&oid).copied().unwrap_or(false) {
            return Err(PrefillError::WrongRecurrentRow);
        }
        Ok(oid)
    }
}

impl PromptHost for Host {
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
        if s.prompt_len == 0 {
            return Err(PrefillError::EmptyPrompt);
        }
        self.begins += 1;
        let oid = self.next_owner;
        self.next_owner += 1;
        self.owners.insert(oid, true);
        self.lanes.insert(s.uid, Vec::new());
        self.owner_count += 1;
        s.cached = 0;
        s.fill_at = 0;
        let slot = preferred.unwrap_or_else(|| self.lanes.len() - 1);
        Ok(State {
            stream: s.uid,
            slot,
            at: 0,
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
        if self
            .lanes
            .get(&s.uid)
            .is_none_or(|h| h.len() != at as usize)
        {
            return Err(PrefillError::PositionMismatch);
        }
        let _ = self.check_owner(s)?;
        self.bound = Some(s.uid);
        if let Some(norm) = self
            .filling
            .get(&s.uid)
            .and_then(|p| p.owner)
            .and_then(|oid| self.owners.get_mut(&oid))
        {
            *norm = false;
        }
        let history = self.lanes.get_mut(&s.uid).expect("lane");
        history.extend_from_slice(&s.prompt[at as usize..][..n as usize]);
        self.calls.push((at, n));
        Ok(())
    }

    fn finish_chunk(&mut self, s: &mut HostStream) -> Result<(), PrefillError> {
        if self.bound != Some(s.uid) {
            return Err(PrefillError::WrongSession);
        }
        let end = self.lanes.get(&s.uid).map_or(0, Vec::len);
        if end > s.prompt_len {
            return Err(PrefillError::LostPromptLookahead);
        }
        let oid = self
            .filling
            .get(&s.uid)
            .and_then(|p| p.owner)
            .ok_or(PrefillError::WrongRecurrentRow)?;
        if let Some(norm) = self.owners.get_mut(&oid) {
            *norm = true;
        }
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
        if self.bound != Some(s.uid) || self.check_owner(s).is_err() {
            return Err(PrefillError::WrongSession);
        }
        if self.lanes.get(&s.uid).map_or(usize::MAX, Vec::len) != at as usize {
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
        let oid = self.check_owner(s)?;
        if self.lanes.get(&s.uid).map_or(usize::MAX, Vec::len) != s.prompt_len {
            return Err(PrefillError::PromptStateMismatch);
        }
        if let Some(p) = self.filling.get_mut(&s.uid) {
            p.owner = None;
        }
        self.owners.remove(&oid);
        self.freed += 1;
        self.ends += 1;
        // Seed the wrapped fake target's lane with the completed prompt so the
        // engine's ordinary first-token draw sees the whole history.
        let raw = s.uid as *mut Stream<'_>;
        // Safety: `uid` is the live stream pointer this host stream was made
        // from; the engine still owns it while `fill_stream` is on the stack.
        // `raw` is the live stream pointer this host stream was made from.
        self.inner
            .prefill(raw)
            .map_err(|_| PrefillError::GpuFailed)?;
        Ok(())
    }

    fn abort_prompt(&mut self, s: &mut HostStream) {
        self.abort_uid(s.uid);
    }

    fn decoding(&self) -> bool {
        false
    }

    fn fill_grows(&self) -> bool {
        false
    }

    fn taps(&self) -> bool {
        false
    }
}

fn map_error(err: PrefillError) -> Error {
    match err {
        PrefillError::Cancelled => Error::Cancelled,
        other => Error::Backend(other.to_string()),
    }
}

/// The upstream `Fake.backend()` vtable over `lanes::fake::Fake`: prompt slots
/// run `prefill_driver`'s callbacks; every other slot forwards to the target.
struct FlashBackend {
    host: Host,
    stepped: bool,
    /// Draft calls seen at the backend seam; shared with the test because the
    /// engine borrows the backend mutably until it drops.
    drafts: Rc<Cell<usize>>,
}

impl FlashBackend {
    fn new(stepped: bool) -> FlashBackend {
        FlashBackend {
            host: Host::new(),
            stepped,
            drafts: Rc::new(Cell::new(0)),
        }
    }

    fn step_raw(&mut self, raw: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        let (key, mut hs) = self.host.take_host(raw);
        let result = callbacks_one(&mut self.host, &mut hs, max_rows);
        let fill_at = hs.fill_at;
        self.host.put_host(key, hs);
        // Safety: the engine's live stream records the driver's progress.
        unsafe {
            (*raw)
                .fill_at
                .store(fill_at, std::sync::atomic::Ordering::Relaxed);
        }
        match result {
            Ok(done) => Ok(Some(!done)),
            Err(err) => Err(map_error(err)),
        }
    }

    fn whole_raw(&mut self, raw: *mut Stream<'_>) -> Result<(), Error> {
        let (key, mut hs) = self.host.take_host(raw);
        let result = callbacks_whole(&mut self.host, &mut hs);
        let fill_at = hs.fill_at;
        self.host.put_host(key, hs);
        // Safety: the engine's live stream records the driver's progress.
        unsafe {
            (*raw)
                .fill_at
                .store(fill_at, std::sync::atomic::Ordering::Relaxed);
        }
        result.map_err(map_error)
    }
}

impl Backend for FlashBackend {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.whole_raw(s)
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.host.inner.first(s, position)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.host.inner.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.host.inner.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.host.inner.verify(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.host.inner.keep(windows, paths)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.drafts.set(self.drafts.get() + 1);
        self.host.inner.draft(requests)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.host.abort_uid(s as usize);
        self.host.streams.remove(&(s as usize));
        self.host.inner.release(s);
    }

    fn has_fill_step(&self) -> bool {
        self.stepped
    }

    fn reports_fill(&self) -> bool {
        self.stepped
    }

    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        if !self.stepped {
            return Ok(None);
        }
        self.step_raw(s, max_rows)
    }

    fn has_cancel_prefill(&self) -> bool {
        true
    }

    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        let (key, mut hs) = self.host.take_host(s);
        let result = cancel(&mut self.host, &mut hs);
        self.host.put_host(key, hs);
        result.map_err(map_error)
    }
}

/// Upstream `prefill_test.zig:291` config helper (exact width 2, one draft,
/// shared exact hidden rows of four).
fn config() -> Config {
    Config::new(
        &Model {
            exact_width: 2,
            mtp: true,
            speculate: true,
            drafts: 1,
            hidden_rows: true,
            streams_exact: true,
            batch_rows: 4,
            max_streams: 2,
            ..Model::default()
        },
        2,
        1,
    )
    .unwrap()
}

/// Mirrors `prefill_test.zig:283` test "flashnext prefill: partial calls cannot
/// draw or draft and max-one EOS opens only after completion".
#[test]
fn partial_calls_cannot_draw_or_draft_and_max_one_eos_opens_only_after_completion() {
    for eos in [false, true] {
        let mut target = FlashBackend::new(true);
        let drafts = target.drafts.clone();
        let cfg = config();
        let mut clock = FixedClock::default();
        let first = fake::next(&TOKENS, None, TOKENS.len() as u64);
        let eos_list: Vec<u32> = if eos { vec![first] } else { Vec::new() };
        let max_new = if eos { 8 } else { 1 };
        let (finished, context, active) = {
            let mut s = Box::new(Stream::init(Spec {
                max_new,
                eos: &eos_list,
                chunks: &[1, 3, 6],
                ..Spec::new("first-only", &TOKENS, max_new)
            }));
            let ptr = &mut *s as *mut Stream<'_>;
            let mut core = Engine::init(&cfg, &mut target, &mut clock);
            // Safety: `ptr` is the live boxed stream owned here.
            assert!(!unsafe { core.fill_stream(ptr, true, 0) }.unwrap());
            assert_eq!(core.active_count(), 0);
            assert_eq!(drafts.get(), 0);
            assert_eq!(s.context.len(), TOKENS.len());
            assert!(s.pending.is_none());
            loop {
                // Safety: `ptr` is the live boxed stream owned here.
                let done = unsafe { core.fill_stream(ptr, false, 0) }.unwrap();
                if done {
                    break;
                }
                assert_eq!(core.active_count(), 0);
                assert_eq!(drafts.get(), 0);
            }
            (s.finished, s.context.clone(), core.active_count())
        };
        assert!(finished);
        assert_eq!(context.len(), TOKENS.len() + 1);
        assert_eq!(context[TOKENS.len()], first);
        assert_eq!(active, 0);
        assert_eq!(target.host.begins, 1);
        assert_eq!(target.host.ends, 1);
        assert_eq!(target.host.owner_count, target.host.freed);
        assert_eq!(target.host.calls, vec![(0, 1), (1, 2), (3, 3), (6, 1)]);
    }
}

/// Port-added: the whole-prompt callback (`prefill_driver::callbacks_whole`)
/// through the same engine `fill_stream` seam opens a max-one or EOS stream in
/// one call only after the driver has consumed every prompt chunk.
#[test]
fn whole_prompt_callback_opens_max_one_and_eos_only_after_every_chunk() {
    for eos in [false, true] {
        let mut target = FlashBackend::new(false);
        let cfg = config();
        let mut clock = FixedClock::default();
        let first = fake::next(&TOKENS, None, TOKENS.len() as u64);
        let eos_list: Vec<u32> = if eos { vec![first] } else { Vec::new() };
        let max_new = if eos { 8 } else { 1 };
        let (finished, context, active) = {
            let mut s = Box::new(Stream::init(Spec {
                max_new,
                eos: &eos_list,
                chunks: &[1, 3, 6],
                ..Spec::new("whole", &TOKENS, max_new)
            }));
            let ptr = &mut *s as *mut Stream<'_>;
            let mut core = Engine::init(&cfg, &mut target, &mut clock);
            // Safety: `ptr` is the live boxed stream owned here.
            assert!(unsafe { core.fill_stream(ptr, true, 0) }.unwrap());
            (s.finished, s.context.clone(), core.active_count())
        };
        assert!(finished);
        assert_eq!(context.len(), TOKENS.len() + 1);
        assert_eq!(context[TOKENS.len()], first);
        assert_eq!(active, 0);
        assert_eq!(target.host.begins, 1);
        assert_eq!(target.host.ends, 1);
        assert_eq!(target.host.calls, vec![(0, 1), (1, 2), (3, 3), (6, 1)]);
        assert_eq!(target.host.owner_count, target.host.freed);
        assert_eq!(target.host.freed, 1);
    }
}
