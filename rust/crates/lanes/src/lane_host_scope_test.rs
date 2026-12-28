//! #2349: a scoped request looks up and keeps only in its scope's store,
//! never the shared cache, never a fallback.
//!
//! Port of `zig/src/core/lane_host_scope_test.zig` (test 1 and the restore
//! refusal walk), plus the port's failure-code check.

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use crate::backend::FixedClock;
    use crate::cache_modes::Span;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use crate::prompt_cache::{
        CacheStore, Lookup, Rules, Saved, Snapshots, Store, StoreError,
    };
    use crate::rows_ask::{Ask, Op};
    use tensorfold_engine::{
        Engine as _, Event, EventSink, FailureCode, Id, Info, Reason, Request,
    };

    #[derive(Clone)]
    struct SavedTokens(Vec<u32>);

    #[derive(Clone, Copy, Default)]
    struct ScopedSnaps;

    impl Snapshots for ScopedSnaps {
        fn bytes(&self, at: u32) -> u64 {
            64 + 4 * u64::from(at)
        }
        fn save(
            &mut self,
            owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<Saved, StoreError> {
            if owner.is_null() {
                return Err(StoreError::CopyFailed);
            }
            // Safety: the host's keep hook passes the job's live boxed stream;
            // the tokens are copied before the hook returns.
            let stream = unsafe { &*(owner as *const crate::stream::Stream<'static>) };
            let n = at as usize;
            if n > stream.prompt().len() {
                return Err(StoreError::CopyFailed);
            }
            Ok(Box::new(SavedTokens(stream.prompt()[..n].to_vec())))
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Err(StoreError::CopyFailed)
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
            let s = saved
                .downcast_ref::<SavedTokens>()
                .expect("the test family's saved tokens");
            &s.0 as *const Vec<u32> as *mut core::ffi::c_void
        }
    }

    struct SharedStore(Arc<Mutex<Store<ScopedSnaps>>>);

    impl CacheStore for SharedStore {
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
            images: &[crate::stream::Image<'_>],
            frame: u32,
        ) -> bool {
            self.0.lock().unwrap().keep_born_frame(
                prompt, born, at, owner, starts, spans, images, frame,
            )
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
            images: &[crate::stream::Image<'_>],
            frame: u32,
        ) -> Lookup {
            self.0.lock().unwrap().lookup_user_frame(
                prompt, born, history_len, rewind_len, user_end, shared, starts, spans, images,
                frame,
            )
        }
        fn imprint_answer(
            &mut self,
            ask: &mut Ask,
            keys: crate::rows_ask::Keys,
            decoded_rows: bool,
        ) {
            self.0
                .lock()
                .unwrap()
                .imprint_answer(ask, keys, decoded_rows);
        }
        fn rows_flush(&mut self, deadline: i128) -> usize {
            self.0.lock().unwrap().rows_flush(deadline)
        }
        fn scopes_deinit(&mut self) {
            self.0.lock().unwrap().scopes_deinit();
        }
        fn scope_count(&self) -> usize {
            self.0.lock().unwrap().scope_count()
        }
        fn scoped_slot(&self, scope: u64) -> Option<usize> {
            self.0.lock().unwrap().scoped_slot(scope)
        }
        fn scoped_dropped(&self, idx: usize) -> bool {
            self.0.lock().unwrap().scoped_dropped(idx)
        }
        fn scoped_gone(&self, idx: usize) -> bool {
            self.0.lock().unwrap().scoped_gone(idx)
        }
        fn scoped_acquire(&mut self, idx: usize) {
            self.0.lock().unwrap().scoped_acquire(idx);
        }
        fn scoped_release(&mut self, idx: usize) {
            self.0.lock().unwrap().scoped_release(idx);
        }
        #[allow(clippy::too_many_arguments)]
        fn scoped_lookup(
            &mut self,
            idx: usize,
            prompt: &[u32],
            born: u32,
            history_len: u32,
            rewind_len: u32,
            user_end: u32,
            message_starts: &[u32],
            shared: &[u32],
            starts: &[u32],
            spans: &[Span],
            images: &[crate::stream::Image<'_>],
            frame: u32,
        ) -> Lookup {
            self.0.lock().unwrap().scoped_lookup(
                idx, prompt, born, history_len, rewind_len, user_end, message_starts, shared,
                starts, spans, images, frame,
            )
        }
        fn scoped_saved_ptr(&mut self, idx: usize, id: u64) -> *mut core::ffi::c_void {
            self.0.lock().unwrap().scoped_saved_ptr(idx, id)
        }
        fn scoped_entry_at(&self, idx: usize, id: u64) -> u32 {
            self.0.lock().unwrap().scoped_entry_at(idx, id)
        }
        fn scoped_counts_kept(&self, idx: usize) -> u64 {
            self.0.lock().unwrap().scoped_counts_kept(idx)
        }
        fn scoped_resumed(&mut self, idx: usize, id: u64, prompt: &[u32], ok: bool) {
            self.0
                .lock()
                .unwrap()
                .scoped_resumed(idx, id, prompt, ok);
        }
        fn scoped_release_entry(&mut self, idx: usize, id: u64) {
            self.0.lock().unwrap().scoped_release_entry(idx, id);
        }
        #[allow(clippy::too_many_arguments)]
        fn scoped_keep_born_frame(
            &mut self,
            idx: usize,
            prompt: &[u32],
            born: u32,
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
            spans: &[Span],
            images: &[crate::stream::Image<'_>],
            frame: u32,
        ) -> bool {
            self.0.lock().unwrap().scoped_keep_born_frame(
                idx, prompt, born, at, owner, starts, spans, images, frame,
            )
        }
        fn scoped_mark_lost(&mut self, idx: usize) {
            self.0.lock().unwrap().scoped_mark_lost(idx);
        }
    }

    #[derive(Clone)]
    struct Boxed(Arc<Mutex<Inner>>);

    #[derive(Default)]
    struct Inner {
        reason: Option<Reason>,
        cached: Option<u32>,
        sent: usize,
        message: String,
        failure_code: Option<FailureCode>,
    }

    impl Boxed {
        fn new() -> Boxed {
            Boxed(Arc::new(Mutex::new(Inner::default())))
        }
        fn wait(&self) -> Reason {
            let until = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                if let Some(r) = self.0.lock().unwrap().reason {
                    return r;
                }
                assert!(std::time::Instant::now() < until, "RequestTimedOut");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        fn cached(&self) -> u32 {
            self.0.lock().unwrap().cached.unwrap_or(0)
        }
        fn sent(&self) -> usize {
            self.0.lock().unwrap().sent
        }
        fn message(&self) -> String {
            self.0.lock().unwrap().message.clone()
        }
        fn failure_code(&self) -> Option<FailureCode> {
            self.0.lock().unwrap().failure_code
        }
    }

    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.0.lock().unwrap();
            match e {
                Event::Prefilled(n) => g.cached = Some(n),
                Event::Tokens(t) => g.sent += t.len(),
                Event::Finished(f) => {
                    g.reason = Some(f.reason);
                    g.message = f.message.clone();
                    g.failure_code = f.failure_code;
                }
                _ => {}
            }
        }
    }

    struct Rig {
        host: Arc<LaneHost>,
        store: Arc<Mutex<Store<ScopedSnaps>>>,
        fake: *mut Fake,
    }

    fn rig() -> Rig {
        let model = Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        };
        let cfg: &'static Config =
            Box::leak(Box::new(Config::new(&model, 8, 7).expect("the pinned shape")));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let fake: *mut Fake = target;
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, target, clock);
        let mut store = Store::new(
            ScopedSnaps,
            Rules {
                min_prompt: 0,
                ..Rules::default()
            },
            1000,
        );
        store.most = 16;
        let store = Arc::new(Mutex::new(store));
        let host = LaneHost::new(
            core,
            Info {
                lanes: 1,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore(Arc::clone(&store))))
        .start();
        Rig { host, store, fake }
    }

    impl Rig {
        fn finish(&self) {
            self.host.stop();
        }
        fn open(&self, scope: u64) {
            let mut ask = Ask::new(Op::ScopeOpen);
            ask.scope = scope;
            let queued = crate::rows_ask::Queued::new(ask);
            assert!(self.host.imprint_ask(queued.clone()), "ask refused");
            assert!(queued.wait(5000), "ask timed out");
            let failed = queued.lock().failed.clone();
            assert_eq!(None, failed);
        }
        fn run(&self, id: Id, r: Request<'static>) -> Boxed {
            let b = Boxed::new();
            self.host
                .submit(id, Box::new(r), Box::new(b.clone()))
                .expect("queue");
            assert!(matches!(b.wait(), Reason::Length | Reason::Failed | Reason::Cancelled));
            b
        }
        fn entries(&self) -> usize {
            self.store.lock().unwrap().entries().len()
        }
        fn scope_entries(&self, scope: u64) -> usize {
            let g = self.store.lock().unwrap();
            let idx = g.scoped_slot(scope).expect("scope open");
            g.scoped.slots[idx].store.entries().len()
        }
        fn scope_lost(&self, scope: u64) -> bool {
            let g = self.store.lock().unwrap();
            let idx = g.scoped_slot(scope).expect("scope open");
            g.scoped.slots[idx].lost
        }
        fn set_refuse_restores(&self, on: bool) {
            // Safety: the test owns the leaked fake core; upstream's test
            // mutates `target.refuse_restores` through the same alias.
            unsafe { (*self.fake).refuse_restores = on };
        }
    }

    const PROMPT: [u32; 6] = [1, 2, 3, 4, 5, 6];

    /// Mirrors `lane_host_scope_test.zig:109`.
    #[test]
    fn a_scoped_request_never_reaches_the_shared_cache_and_an_unknown_scope_fails_instead_of_falling_back() {
        let r = rig();
        r.open(7);
        let shared = || Request {
            prompt: &PROMPT,
            max_tokens: 2,
            history_len: 4,
            ..Request::default()
        };
        let scoped = || Request {
            prompt: &PROMPT,
            max_tokens: 2,
            history_len: 4,
            scope: 7,
            ..Request::default()
        };
        let unknown = Request {
            prompt: &PROMPT,
            max_tokens: 2,
            history_len: 4,
            scope: 9,
            ..Request::default()
        };
        let b1 = r.run(1, shared());
        assert_eq!(Some(Reason::Length), b1.0.lock().unwrap().reason);
        assert_eq!(1, r.entries());

        // the shared cache holds this very prompt's state; the scoped request
        // must not resume from it
        let first = r.run(2, scoped());
        assert_eq!(Some(Reason::Length), first.0.lock().unwrap().reason);
        assert_eq!(0, first.cached());
        assert_eq!(1, r.entries());
        assert_eq!(1, r.scope_entries(7));

        // its own next turn resumes from its own store
        let again = r.run(3, scoped());
        assert_eq!(Some(Reason::Length), again.0.lock().unwrap().reason);
        assert!(again.cached() > 0);
        assert_eq!(1, r.entries());

        // an ordinary request still resumes from the shared cache only
        let plain = r.run(4, shared());
        assert!(plain.cached() > 0);

        // a scope with no store on this host: the request fails, nothing is
        // looked up or kept anywhere
        let refused = r.run(5, unknown);
        assert_eq!(Some(Reason::Failed), refused.0.lock().unwrap().reason);
        assert_eq!(0, refused.cached());
        assert_eq!(0, refused.sent());
        assert_eq!(Some(FailureCode::HandoverNotLoaded), refused.failure_code());
        assert!(refused.message().starts_with("handover_not_loaded"));
        assert_eq!(1, r.entries());

        r.finish();
        assert_eq!(0, r.store.lock().unwrap().scope_count());
    }

    /// Mirrors the restore-refusal walk of `lane_host_scope_test.zig:236`:
    /// a handed-over state that will not restore fails before any token, and
    /// the scope stays gone for every later request.
    #[test]
    fn a_scoped_request_whose_handed_over_state_wont_restore_fails_before_any_token() {
        let r = rig();
        r.open(7);
        let scoped = || Request {
            prompt: &PROMPT,
            max_tokens: 2,
            history_len: 4,
            scope: 7,
            ..Request::default()
        };
        let kept = r.run(1, scoped());
        assert_eq!(Some(Reason::Length), kept.0.lock().unwrap().reason);
        assert_eq!(1, r.scope_entries(7));
        let shared_before = r.entries();
        r.set_refuse_restores(true); // the next restore of a kept state fails
        let refused = r.run(2, scoped());
        assert_eq!(Some(Reason::Failed), refused.0.lock().unwrap().reason);
        assert!(refused.message().contains("handover_not_loaded"));
        assert_eq!(Some(FailureCode::HandoverNotLoaded), refused.failure_code());
        assert_eq!(0, refused.sent()); // nothing of the fresh prefill reached the client
        assert_eq!(shared_before, r.entries());
        assert!(r.scope_lost(7));
        r.set_refuse_restores(false);
        // the same request again, now with an empty/lost store: it fails
        // again, it does not prefill in the handover's place
        let again = r.run(3, scoped());
        assert_eq!(Some(Reason::Failed), again.0.lock().unwrap().reason);
        assert!(again.message().contains("handover_not_loaded"));
        assert_eq!(0, again.sent());
        assert_eq!(shared_before, r.entries());
        // an ordinary request is unaffected
        let plain = r.run(4, Request {
            prompt: &PROMPT,
            max_tokens: 2,
            history_len: 4,
            ..Request::default()
        });
        assert_eq!(Some(Reason::Length), plain.0.lock().unwrap().reason);
        assert!(plain.sent() > 0);
        r.finish();
    }
}
