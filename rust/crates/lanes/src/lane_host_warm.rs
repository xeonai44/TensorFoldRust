//! A lane host's warm pass: a prompt-only request on a `warm_turns` engine,
//! prefilled so the cache keeps its end.
//!
//! Port of `zig/src/core/lane_host_warm.zig` (47 lines). The pass runs on the
//! engine thread with the synchronous host; `other_work` reads the host's
//! shared lists rather than the core's live pointer list (the core mutex is
//! held across the backend prefill call), so the yield hook never re-locks it.

use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use tensorfold_engine::Reason;

use crate::lane_host::{Job, LaneHost, Shared};
use crate::lane_host_end;
use crate::prompt_cache::CacheStore;
use crate::stream::{CancelCheck, Stream};

/// The yield hook a background prompt pass carries: true when real work waits
/// (upstream `LaneHost.yieldsTo` + `lane_host_warm.zig:44  otherWork`).
pub struct OtherWork {
    pub host: Weak<LaneHost>,
    pub job: Weak<Mutex<Job>>,
}

impl CancelCheck for OtherWork {
    fn is_cancelled(&mut self) -> bool {
        let (Some(h), Some(j)) = (self.host.upgrade(), self.job.upgrade()) else {
            return false;
        };
        other_work(&h, &j)
    }
}

/// A prompt-only pass on a `warm_turns` engine: the backend prefills, the cache
/// keeps its end (a mark, if keyed on).
///
/// Upstream: `lane_host_warm.zig:7  pub fn pass`.
pub fn pass(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    let store = h.cache_handle().cloned();
    if let Some(store) = &store {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if j.marks.is_empty() {
            let keep = {
                let s = store.lock().unwrap_or_else(|e| e.into_inner());
                keeps_end(&**s, &j)
            };
            if !keep {
                drop(j);
                return lane_host_end::cancel(h, job); // it would keep nothing
            }
        }
    }
    crate::lane_host_load::calling(h, job);
    let ptr = {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        match j.stream.as_ref() {
            Some(s) => &**s as *const Stream<'static> as *mut Stream<'static>,
            None => {
                drop(j);
                return lane_host_end::cancel(h, job);
            }
        }
    };
    let result = {
        let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        core.backend.prefill(ptr)
    };
    if let Err(e) = result {
        return match e {
            crate::Error::Cancelled => lane_host_end::cancel(h, job),
            crate::Error::Yielded => {
                crate::lane_host_load::yielded(h);
                lane_host_end::cancel(h, job)
            }
            other => lane_host_end::drop_failed_error(h, job, &other),
        };
    }
    // #2349: a scoped warm pass whose handed-over state failed to restore
    // fails before its prefix is reported or kept.
    let refused = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        crate::lane_host::refuses_handover_locked(h, &mut j)
    };
    if refused {
        h.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend
            .release(ptr);
        crate::lane_host_fill::unfill(h, job);
        {
            let mut shared = h.lock();
            if let Some(at) = shared.admitted.iter().position(|j| Arc::ptr_eq(j, job)) {
                shared.admitted.remove(at);
            }
        }
        lane_host_end::finish_job(
            h,
            job,
            Reason::Failed,
            crate::lane_host::HANDOVER_REFUSED_REASON,
            false,
        );
        return true;
    }
    let began = job.lock().unwrap_or_else(|e| e.into_inner()).began;
    crate::lane_host::prefilled(h, job, began, ptr);
    if let Some(store) = &store {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let keep = {
            let s = store.lock().unwrap_or_else(|e| e.into_inner());
            keeps_end(&**s, &j)
        };
        if keep {
            let spans: Vec<crate::cache_modes::Span> = if h.decoded_rows() {
                j.request
                    .decode_spans
                    .iter()
                    .map(|s| [s.start, s.end])
                    .collect()
            } else {
                Vec::new()
            };
            let salt = j.request.cache_salt();
            let continuation = j.request.is_warm_continuation();
            let born = j.request.born_len();
            let chunks = j.request.chunks;
            let len = j.request.prompt.len() as u32;
            let key: Vec<u32> = if j.key.is_empty() {
                j.request.cache_key().to_vec()
            } else {
                j.key.clone()
            };
            let frame = j.frame;
            let mut s = store.lock().unwrap_or_else(|e| e.into_inner());
            let _ = s.warm_keep_end(
                &key,
                born,
                len,
                ptr as *mut core::ffi::c_void,
                chunks,
                &spans,
                &[],
                frame,
                salt,
                continuation,
                &mut j.request_gen,
            );
        }
    }
    h.core
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .backend
        .release(ptr);
    crate::lane_host_fill::unfill(h, job);
    {
        let mut shared = h.lock();
        if let Some(at) = shared.admitted.iter().position(|j| Arc::ptr_eq(j, job)) {
            shared.admitted.remove(at);
        }
    }
    lane_host_end::finish_job(h, job, Reason::Length, "", false);
    true
}

/// Whether the cache keeps the pass's end: not untaught, no lookahead, and
/// with `warm_usable` a resumable row.
///
/// Upstream: `lane_host_warm.zig:38  fn keepsEnd`.
fn keeps_end(store: &dyn CacheStore, job: &Job) -> bool {
    !job.request.untaught
        && store.rule_lookahead() == 0
        && (!store.rule_warm_usable()
            || store.usable_at(job.request.prompt.len() as u32, job.request.chunks))
}

/// Work a background pass gives way to: a queued foreground request, another
/// prompt filling, a decoding stream.
///
/// Upstream: `lane_host_warm.zig:44  pub fn otherWork`.
pub fn other_work(h: &LaneHost, job: &Arc<Mutex<Job>>) -> bool {
    let shared = h.lock();
    other_work_locked(h, &shared, job)
}

fn other_work_locked(h: &LaneHost, shared: &Shared, job: &Arc<Mutex<Job>>) -> bool {
    if shared.filling.iter().any(|j| !Arc::ptr_eq(j, job)) {
        return true; // the lane thread's own list: the pass runs on it
    }
    if let Some(first) = shared.queued.first()
        && !first
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .request
            .background
    {
        return true; // a foreground request is waiting
    }
    let _ = h;
    // A decoding stream's job is started with an unfinished stream (the core's
    // live list cannot be locked from inside its own prompt pass).
    shared.admitted.iter().any(|j| {
        !Arc::ptr_eq(j, job) && {
            let g = j.lock().unwrap_or_else(|e| e.into_inner());
            g.started && g.stream.as_ref().is_some_and(|s| !s.finished)
        }
    })
}

/// Waits `warm_quiet` for other work (a request, a decoding stream, a cancel):
/// true if none came.
///
/// Upstream: `lane_host.zig:258  fn quiet`.
pub fn quiet(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    let ns = h.warm_quiet_ns();
    if ns == 0 {
        return true;
    }
    let deadline = Instant::now() + Duration::from_nanos(ns);
    let id = job.lock().unwrap_or_else(|e| e.into_inner()).id;
    let (lock, wake) = &**h.shared_handle();
    let mut shared = lock.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let closing = h.closing.load(std::sync::atomic::Ordering::Acquire) || shared.closing;
        if closing {
            return false;
        }
        if shared.cancels.contains(&id) {
            return false;
        }
        if other_work_locked(h, &shared, job) {
            crate::lane_host_load::yielded(h);
            return false;
        }
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        let (guard, _) = wake
            .wait_timeout(shared, deadline - now)
            .unwrap_or_else(|e| e.into_inner());
        shared = guard;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::FixedClock;
    use crate::cache_modes::Span;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::prompt_cache::{Lookup, Rules, Saved, Snapshots, Store, StoreError};
    use crate::stream::{Image, Stream};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex as StdMutex;
    use tensorfold_engine::Engine as _;
    use tensorfold_core::prompt_rules::Warm;
    use tensorfold_engine::{
        Event, EventSink, Id, Info, Reason as ApiReason, Request,
    };

    /// A family's snapshot over host memory: the bytes a state charges and an
    /// owned marker box (the warm tests never restore through the fake).
    #[derive(Clone, Default)]
    struct WarmSnaps;

    impl Snapshots for WarmSnaps {
        fn bytes(&self, at: u32) -> u64 {
            64 + 4 * u64::from(at)
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<Saved, StoreError> {
            if at == 0 {
                return Err(StoreError::NotAtMark);
            }
            Ok(Box::new(at))
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Err(StoreError::CopyFailed)
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }

    struct SharedWarm(Arc<StdMutex<Store<WarmSnaps>>>);

    impl CacheStore for SharedWarm {
        fn lookup_rewind(
            &mut self,
            prompt: &[u32],
            history_len: u32,
            rewind_len: u32,
            shared: &[u32],
            starts: &[u32],
        ) -> Lookup {
            self.0
                .lock()
                .unwrap()
                .lookup_rewind(prompt, history_len, rewind_len, shared, starts, &[])
        }
        fn lookup_rewind_spans(
            &mut self,
            prompt: &[u32],
            history_len: u32,
            rewind_len: u32,
            shared: &[u32],
            starts: &[u32],
            spans: &[Span],
        ) -> Lookup {
            self.0
                .lock()
                .unwrap()
                .lookup_rewind(prompt, history_len, rewind_len, shared, starts, spans)
        }
        fn lookup_user_frame(
            &mut self,
            prompt: &[u32],
            born: u32,
            history_len: u32,
            rewind_len: u32,
            user_end: u32,
            shared: &[u32],
            starts: &[u32],
            spans: &[Span],
            images: &[Image<'_>],
            frame: u32,
        ) -> Lookup {
            self.0.lock().unwrap().lookup_user_frame(
                prompt, born, history_len, rewind_len, user_end, shared, starts, spans, images,
                frame,
            )
        }
        fn keep(
            &mut self,
            prompt: &[u32],
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
        ) -> bool {
            self.0.lock().unwrap().keep(prompt, at, owner, starts, &[])
        }
        fn keep_spans(
            &mut self,
            prompt: &[u32],
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
            spans: &[Span],
        ) -> bool {
            self.0
                .lock()
                .unwrap()
                .keep(prompt, at, owner, starts, spans)
        }
        fn keep_born_frame(
            &mut self,
            prompt: &[u32],
            born: u32,
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
            spans: &[Span],
            images: &[Image<'_>],
            frame: u32,
        ) -> bool {
            self.0.lock().unwrap().keep_born_frame(
                prompt, born, at, owner, starts, spans, images, frame,
            )
        }
        fn warm_keep_end(
            &mut self,
            prompt: &[u32],
            born: u32,
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
            spans: &[Span],
            images: &[Image<'_>],
            frame: u32,
            salt: Option<u64>,
            continuation: bool,
            request_gen: &mut u64,
        ) -> bool {
            CacheStore::warm_keep_end(
                &mut *self.0.lock().unwrap(),
                prompt,
                born,
                at,
                owner,
                starts,
                spans,
                images,
                frame,
                salt,
                continuation,
                request_gen,
            )
        }
        fn set_lookup_scope(&mut self, salt: Option<u64>, message_starts: &[u32]) {
            self.0
                .lock()
                .unwrap()
                .set_lookup_scope(salt, message_starts)
        }
        fn rule_lookahead(&self) -> u32 {
            self.0.lock().unwrap().rule_lookahead()
        }
        fn rule_warm_usable(&self) -> bool {
            self.0.lock().unwrap().rule_warm_usable()
        }
        fn usable_at(&self, at: u32, starts: &[u32]) -> bool {
            self.0.lock().unwrap().usable_at(at, starts)
        }
        fn entry_meta(&self, id: u64) -> Option<crate::prompt_cache::EntryMeta> {
            self.0.lock().unwrap().entry_meta(id)
        }
        fn entries_meta(&self) -> Vec<crate::prompt_cache::EntryMeta> {
            self.0.lock().unwrap().entries_meta()
        }
        fn set_reservation_guard(&mut self, guard: Option<crate::prompt_cache_reserve::Guard>) {
            self.0.lock().unwrap().set_reservation_guard(guard);
        }
        fn set_keep_others(&mut self, on: bool) {
            self.0.lock().unwrap().set_keep_others(on);
        }
        fn held_bytes(&self) -> u64 {
            self.0.lock().unwrap().held_bytes()
        }
        fn budget_total(&self) -> u64 {
            self.0.lock().unwrap().budget_total()
        }
        fn most_entries(&self) -> usize {
            self.0.lock().unwrap().most_entries()
        }
        fn entry_count(&self) -> usize {
            self.0.lock().unwrap().entry_count()
        }
        fn bump_failed(&mut self) {
            self.0.lock().unwrap().bump_failed();
        }
        fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
            self.0.lock().unwrap().resumed(id, prompt, ok);
        }
        fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
            let mut g = self.0.lock().unwrap();
            CacheStore::saved_ptr(&mut *g, id)
        }
        fn entry_at(&self, id: u64) -> u32 {
            self.0.lock().unwrap().entry_at(id)
        }
        fn clear(&mut self) {
            self.0.lock().unwrap().clear();
        }
        fn counts_kept(&self) -> u64 {
            self.0.lock().unwrap().counts_kept()
        }
        fn report(&mut self, prompt: usize, from: u32, kept: u64, now: i128) {
            self.0.lock().unwrap().report(prompt, from, kept, now);
        }
    }

    #[derive(Clone)]
    struct Boxed(Arc<StdMutex<BoxedInner>>);

    #[derive(Default)]
    struct BoxedInner {
        done: Option<ApiReason>,
        tokens: usize,
        cached: Option<u32>,
    }

    impl Boxed {
        fn new() -> Boxed {
            Boxed(Arc::new(StdMutex::new(BoxedInner::default())))
        }
        fn clone_boxed(&self) -> Boxed {
            Boxed(Arc::clone(&self.0))
        }
        fn wait(&self) -> ApiReason {
            let until = Instant::now() + Duration::from_secs(30);
            loop {
                if let Some(r) = self.0.lock().unwrap().done {
                    return r;
                }
                assert!(Instant::now() < until, "ReplyNeverFinished");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.0.lock().unwrap();
            match e {
                Event::Tokens(t) => g.tokens += t.len(),
                Event::Prefilled(c) => g.cached = Some(c),
                Event::Finished(f) => g.done = Some(f.reason),
                _ => {}
            }
        }
    }

    fn core_with(setup: impl FnOnce(&mut Fake)) -> (crate::engine::Engine<'static>, *mut Fake) {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model {
                    exact_width: 8,
                    gpu_tokens: true,
                    hidden_rows: true,
                    ..Model::default()
                },
                8,
                7,
            )
            .expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        setup(fake);
        let fake_ptr: *mut Fake = fake;
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        (crate::engine::Engine::init(cfg, fake, clock), fake_ptr)
    }

    fn leak(tokens: &[u32]) -> &'static [u32] {
        Box::leak(tokens.to_vec().into_boxed_slice())
    }

    /// Install the stream-aware prefill hook before the host takes the core.
    /// `slot` holds the started host once it exists; the hook runs on the
    /// engine thread after requests are submitted.
    fn install_stream_hook(
        fake: *mut Fake,
        hook: impl for<'a> FnMut(*mut Stream<'a>, usize) + 'static,
    ) {
        // SAFETY: the leaked fake is the core's backend and outlives the host;
        // the hook is installed before `start` spawns the engine thread.
        unsafe {
            (*fake).prefill_stream_hook = Some(Box::new(hook));
        }
    }

    type HostSlot = Arc<StdMutex<Option<Arc<LaneHost>>>>;

    fn new_slot() -> HostSlot {
        Arc::new(StdMutex::new(None))
    }

    /// Upstream: `lane_host_warm_test.zig:69  test "a background warm pass
    /// steps aside for a request that arrives during it, and the request runs"`.
    #[test]
    fn a_background_warm_pass_steps_aside_for_a_request_that_arrives_during_it_and_the_request_runs() {
        let (core, fake) = core_with(|f| {
            f.prefill_chunks = 3;
        });
        let slot = new_slot();
        struct Arrival {
            slot: HostSlot,
            request: Option<Box<Request<'static>>>,
            real: Boxed,
            sent: bool,
        }
        let prompt = leak(&[2, 7, 1, 8]);
        let arrival = Arrival {
            slot: Arc::clone(&slot),
            request: Some(Box::new(Request {
                prompt,
                max_tokens: 48,
                ..Request::default()
            })),
            real: Boxed::new(),
            sent: false,
        };
        let arrival = Arc::new(StdMutex::new(arrival));
        let hook_state = Arc::clone(&arrival);
        install_stream_hook(fake, move |s, chunk| {
            // SAFETY: the hook receives the engine's live stream pointer.
            if unsafe { (*s).max_new } != 0 || chunk != 0 {
                return;
            }
            let mut a = hook_state.lock().unwrap();
            if a.sent {
                return;
            }
            let Some(host) = a.slot.lock().unwrap().clone() else {
                return;
            };
            let Some(request) = a.request.take() else {
                return;
            };
            a.sent = true;
            let sink = a.real.clone_boxed();
            drop(a);
            let _ = tensorfold_engine::Engine::submit(host.as_ref(), 2, request, Box::new(sink));
        });
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                warm_turns: true,
                ..Info::default()
            },
        )
        .start();
        *slot.lock().unwrap() = Some(Arc::clone(&host));
        let warm = Boxed::new();
        let real = arrival.lock().unwrap().real.clone_boxed();
        host.submit(
            1,
            Box::new(Request {
                prompt,
                max_tokens: 0,
                background: true,
                ..Request::default()
            }),
            Box::new(warm.clone_boxed()),
        )
        .unwrap();
        assert_eq!(ApiReason::Cancelled, warm.wait()); // it stepped aside at its next chunk
        assert_eq!(ApiReason::Length, real.wait());
        assert_eq!(48, real.0.lock().unwrap().tokens);
        host.stop();
    }

    /// Upstream: `lane_host_warm_test.zig:107  test "a warm pass waits for a quiet
    /// engine: a request sent right after the reply goes first and the pass runs no chunk"`.
    #[test]
    fn a_warm_pass_waits_for_a_quiet_engine_a_request_sent_right_after_the_reply_goes_first_and_the_pass_runs_no_chunk() {
        let (core, fake) = core_with(|f| {
            f.prefill_chunks = 3;
        });
        let chunks = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&chunks);
        install_stream_hook(fake, move |s, _| {
            // SAFETY: the hook receives the engine's live stream pointer.
            if unsafe { (*s).max_new } == 0 {
                c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        });
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                warm_turns: true,
                ..Info::default()
            },
        );
        host.set_warm_quiet_ns(30 * 1_000_000_000);
        let host = host.start();
        let prompt = leak(&[2, 7, 1, 8]);
        let warm = Boxed::new();
        let real = Boxed::new();
        host.submit(
            1,
            Box::new(Request {
                prompt,
                max_tokens: 0,
                background: true,
                ..Request::default()
            }),
            Box::new(warm.clone_boxed()),
        )
        .unwrap();
        loop {
            let taken = host.lock().queued.is_empty();
            if taken {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        host.submit(
            2,
            Box::new(Request {
                prompt,
                max_tokens: 48,
                ..Request::default()
            }),
            Box::new(real.clone_boxed()),
        )
        .unwrap();
        assert_eq!(ApiReason::Length, real.wait());
        assert_eq!(48, real.0.lock().unwrap().tokens);
        assert_eq!(ApiReason::Cancelled, warm.wait());
        assert_eq!(0, chunks.load(std::sync::atomic::Ordering::Relaxed));
        host.stop();
    }

    /// Upstream: `lane_host_warm_test.zig:143  test "a warm pass with no request
    /// after it runs once the engine has been quiet"`.
    #[test]
    fn a_warm_pass_with_no_request_after_it_runs_once_the_engine_has_been_quiet() {
        let (core, fake) = core_with(|f| {
            f.prefill_chunks = 3;
        });
        let chunks = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&chunks);
        install_stream_hook(fake, move |s, _| {
            // SAFETY: the hook receives the engine's live stream pointer.
            if unsafe { (*s).max_new } == 0 {
                c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        });
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                warm_turns: true,
                ..Info::default()
            },
        );
        host.set_warm_quiet_ns(20 * 1_000_000);
        let host = host.start();
        let prompt = leak(&[2, 7, 1, 8]);
        let warm = Boxed::new();
        let t0 = Instant::now();
        host.submit(
            1,
            Box::new(Request {
                prompt,
                max_tokens: 0,
                background: true,
                ..Request::default()
            }),
            Box::new(warm.clone_boxed()),
        )
        .unwrap();
        assert_eq!(ApiReason::Length, warm.wait());
        assert!(t0.elapsed() >= Duration::from_millis(20));
        assert_eq!(3, chunks.load(std::sync::atomic::Ordering::Relaxed));
        host.stop();
    }

    /// Upstream: `lane_host_warm_test.zig:169  test "a warm pass its cache keeps
    /// nothing of runs no chunk: no planned mark, and the end a lookahead short"`.
    #[test]
    fn a_warm_pass_its_cache_keeps_nothing_of_runs_no_chunk() {
        let (core, fake) = core_with(|f| {
            f.prefill_chunks = 3;
        });
        let chunks = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&chunks);
        install_stream_hook(fake, move |s, _| {
            // SAFETY: the hook receives the engine's live stream pointer.
            if unsafe { (*s).max_new } == 0 {
                c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        });
        // Flash Next's rules: states at chunk starts only, a token of lookahead.
        let store = Arc::new(StdMutex::new(Store::new(
            WarmSnaps,
            Rules {
                lookahead: 1,
                planned: true,
                warm: Warm::On,
                ..Rules::default()
            },
            400,
        )));
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                warm_turns: true,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedWarm(Arc::clone(&store))));
        let host = host.start();
        let prompt = leak(&[2, 7, 1, 8, 2, 8]);
        let warm = Boxed::new();
        host.submit(
            1,
            Box::new(Request {
                prompt,
                max_tokens: 0,
                background: true,
                born: 4,
                history_len: prompt.len() as u32,
                ..Request::default()
            }),
            Box::new(warm.clone_boxed()),
        )
        .unwrap();
        assert_eq!(ApiReason::Cancelled, warm.wait());
        assert_eq!(0, chunks.load(std::sync::atomic::Ordering::Relaxed));
        host.stop();
    }

    /// Upstream: `lane_host_warm_test.zig:209  test "a warm_usable store keeps a
    /// warm pass's grid mark but not its end off the grid; without it, the end too"`.
    #[test]
    fn a_warm_usable_store_keeps_a_warm_passs_grid_mark_but_not_its_end_off_the_grid_without_it_the_end_too() {
        for usable in [true, false] {
            let (core, _fake) = core_with(|_| {});
            // dots.mocr's rules, scaled down: a grid of 4 and no request starts,
            // so only multiples of 4 resume. min_prompt 0 because the port's
            // marks plan short planned prompts only without the old floor.
            let store = Arc::new(StdMutex::new(Store::new(
                WarmSnaps,
                Rules {
                    planned: true,
                    grid: 4,
                    warm: Warm::On,
                    warm_usable: usable,
                    min_prompt: 0,
                    ..Rules::default()
                },
                400,
            )));
            let host = LaneHost::new(
                core,
                Info {
                    lanes: 2,
                    warm_turns: true,
                    ..Info::default()
                },
            )
            .with_cache(Box::new(SharedWarm(Arc::clone(&store))));
            let host = host.start();
            let prompt = leak(&[2, 7, 1, 8, 2, 8]);
            let warm = Boxed::new();
            host.submit(
                1,
                Box::new(Request {
                    prompt,
                    max_tokens: 0,
                    background: true,
                    born: 4,
                    history_len: prompt.len() as u32,
                    ..Request::default()
                }),
                Box::new(warm.clone_boxed()),
            )
            .unwrap();
            assert_eq!(ApiReason::Length, warm.wait());
            host.stop();
            let s = store.lock().unwrap();
            let mut at4 = false;
            let mut at6 = false;
            for e in s.entries() {
                at4 = at4 || e.at == 4;
                at6 = at6 || e.at == 6;
            }
            assert!(at4, "usable={usable}");
            assert_eq!(!usable, at6, "usable={usable}");
        }
    }

    /// Upstream: `lane_host_warm_test.zig:243  test "a one-snapshot store keeps the
    /// warm pass's usable mark over an unusable end; the next request resumes the mark"`.
    #[test]
    fn a_one_snapshot_store_keeps_the_warm_passs_usable_mark_over_an_unusable_end_the_next_request_resumes_the_mark() {
        for usable in [true, false] {
            let (core, _fake) = core_with(|_| {});
            // A budget of one snapshot (88 B) fits either state, never both.
            let store = Arc::new(StdMutex::new(Store::new(
                WarmSnaps,
                Rules {
                    planned: true,
                    grid: 4,
                    warm: Warm::On,
                    warm_usable: usable,
                    min_prompt: 0,
                    ..Rules::default()
                },
                100,
            )));
            let host = LaneHost::new(
                core,
                Info {
                    lanes: 2,
                    warm_turns: true,
                    ..Info::default()
                },
            )
            .with_cache(Box::new(SharedWarm(Arc::clone(&store))));
            let host = host.start();
            let prompt = leak(&[2, 7, 1, 8, 2, 8]);
            let warm = Boxed::new();
            host.submit(
                1,
                Box::new(Request {
                    prompt,
                    max_tokens: 0,
                    background: true,
                    born: 4,
                    history_len: prompt.len() as u32,
                    ..Request::default()
                }),
                Box::new(warm.clone_boxed()),
            )
            .unwrap();
            assert_eq!(ApiReason::Length, warm.wait());
            host.stop();
            // The unusable end must not cost the usable mark: a follow-up
            // resumes the grid mark, or nothing.
            let longer = [2u32, 7, 1, 8, 2, 8, 3, 1];
            let mut s = store.lock().unwrap();
            let follow = s.lookup(&longer, longer.len() as u32, &[], &[], &[]);
            let at = follow
                .entry
                .map(|id| s.entry(id).at)
                .unwrap_or(0);
            assert_eq!(if usable { 4 } else { 0 }, at, "usable={usable}");
        }
    }

    /// Upstream: `lane_host_warm_test.zig:417  test "a host advertises warm
    /// turns only beside a kept-state store"`.
    #[test]
    fn a_host_advertises_warm_turns_only_beside_a_kept_state_store() {
        let mut host = LaneHost::test_host(2);
        host.advertise_cache(false);
        assert!(!host.info().prompt_cache && !host.info().warm_turns);
        host.advertise_cache(true);
        assert!(host.info().prompt_cache && host.info().warm_turns);
    }

    /// Upstream: `lane_host_warm_test.zig:443  test "a warm pass gives way to a
    /// request still filling its prompt: no quiet wait behind it, a yield at its
    /// first chunk"`.
    #[test]
    fn a_warm_pass_gives_way_to_a_request_still_filling_its_prompt_no_quiet_wait_behind_it_a_yield_at_its_first_chunk() {
        for quiet in [0u64, 30 * 1_000_000_000] {
            let (core, fake) = core_with(|f| {
                f.prefill_chunks = 3;
                f.stepped();
            });
            let warm_chunks = Arc::new(AtomicUsize::new(0));
            let wc = Arc::clone(&warm_chunks);
            let slot = new_slot();
            let slot_hook = Arc::clone(&slot);
            struct Behind {
                request: Option<Box<Request<'static>>>,
                warm: Boxed,
                sent: bool,
            }
            let prompt = leak(&[2, 7, 1, 8]);
            let behind = Behind {
                request: Some(Box::new(Request {
                    prompt,
                    max_tokens: 0,
                    background: true,
                    ..Request::default()
                })),
                warm: Boxed::new(),
                sent: false,
            };
            let behind = Arc::new(StdMutex::new(behind));
            let hook_state = Arc::clone(&behind);
            install_stream_hook(fake, move |s, chunk| {
                // SAFETY: the hook receives the engine's live stream pointer.
                let warm = unsafe { (*s).max_new } == 0;
                if warm {
                    wc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if warm || chunk != 0 {
                    return;
                }
                let Some(host) = slot_hook.lock().unwrap().clone() else {
                    return;
                };
                let mut b = hook_state.lock().unwrap();
                if b.sent {
                    return;
                }
                let Some(request) = b.request.take() else {
                    return;
                };
                b.sent = true;
                let sink = b.warm.clone_boxed();
                drop(b);
                let _ = tensorfold_engine::Engine::submit(host.as_ref(), 1, request, Box::new(sink));
            });
            let host = LaneHost::new(
                core,
                Info {
                    lanes: 2,
                    warm_turns: true,
                    ..Info::default()
                },
            );
            host.set_warm_quiet_ns(quiet);
            let host = host.start();
            *slot.lock().unwrap() = Some(Arc::clone(&host));
            let warm = behind.lock().unwrap().warm.clone_boxed();
            let real = Boxed::new();
            host.submit(
                2,
                Box::new(Request {
                    prompt,
                    max_tokens: 48,
                    ..Request::default()
                }),
                Box::new(real.clone_boxed()),
            )
            .unwrap();
            assert_eq!(ApiReason::Length, real.wait());
            assert_eq!(48, real.0.lock().unwrap().tokens);
            assert_eq!(ApiReason::Cancelled, warm.wait());
            // without the wait, the pass asked before its next chunk; with it,
            // the GPU never ran one of it
            assert_eq!(
                usize::from(quiet == 0),
                warm_chunks.load(std::sync::atomic::Ordering::Relaxed),
                "quiet={quiet}"
            );
            host.stop();
        }
    }
}
