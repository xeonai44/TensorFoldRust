//! Image frame identities through the real shared host and prompt cache.
//!
//! Port of `zig/src/core/lane_host_frame_test.zig` (131 lines): identical
//! image content under another frame cannot resume its cached state, image
//! repeats use the effective key and preserve output tokens, and image repeats
//! stay out of the repeat log unless the family keys them.

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex as StdMutex};

    use crate::backend::FixedClock;
    use crate::cache_modes::Span;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use crate::prompt_cache::{
        CacheStore, EntryMeta, Lookup, Rules, Saved, Snapshots, Store, StoreError,
    };
    use crate::prompt_cache_reserve::{Guard, Room};
    use crate::stream::Image;
    use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

    struct SavedTokens(Vec<u32>);

    #[derive(Clone, Copy, Default)]
    struct FrameSnaps;

    impl Snapshots for FrameSnaps {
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

    struct SharedTest(Arc<StdMutex<Store<FrameSnaps>>>);

    impl CacheStore for SharedTest {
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
            images: &[Image<'_>],
            frame: u32,
        ) -> bool {
            self.0.lock().unwrap().keep_born_frame(
                prompt, born, at, owner, starts, spans, images, frame,
            )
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
        fn entry_meta(&self, id: u64) -> Option<EntryMeta> {
            self.0.lock().unwrap().entry_meta(id)
        }
        fn entry_meta_by_serial(&self, serial: u64) -> Option<EntryMeta> {
            self.0.lock().unwrap().entry_meta_by_serial(serial)
        }
        fn entries_meta(&self) -> Vec<EntryMeta> {
            self.0.lock().unwrap().entries_meta()
        }
        fn set_reservation_guard(&mut self, guard: Option<Guard>) {
            self.0.lock().unwrap().set_reservation_guard(guard);
        }
        fn take_reservation_guard(&mut self) -> Option<Guard> {
            self.0.lock().unwrap().take_reservation_guard()
        }
        fn set_keep_others(&mut self, on: bool) {
            self.0.lock().unwrap().set_keep_others(on);
        }
        fn keep_others_on(&self) -> bool {
            self.0.lock().unwrap().keep_others_on()
        }
        fn salt_scope(&self) -> Option<u64> {
            self.0.lock().unwrap().salt_scope()
        }
        fn set_salt_scope(&mut self, salt: Option<u64>) {
            self.0.lock().unwrap().set_salt_scope(salt);
        }
        fn request_generation(&self) -> u64 {
            self.0.lock().unwrap().request_generation()
        }
        fn set_request_generation(&mut self, generation: u64) {
            self.0.lock().unwrap().set_request_generation(generation);
        }
        fn mint_request_gen(&mut self, continuation: bool) -> u64 {
            self.0.lock().unwrap().mint_request_gen(continuation)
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
        fn family_bytes(&self, at: u32) -> u64 {
            self.0.lock().unwrap().family_bytes(at)
        }
        fn family_has_trim(&self) -> bool {
            self.0.lock().unwrap().family_has_trim()
        }
        fn spare_bytes(&mut self) -> u64 {
            self.0.lock().unwrap().spare_bytes()
        }
        fn evictable_room(&mut self, skip: Option<u64>, prompt: &[u32]) -> Room {
            self.0.lock().unwrap().evictable_room(skip, prompt)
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
        fn repeat_note(&mut self, tokens: &[u32]) {
            self.0.lock().unwrap().repeat_note(tokens);
        }
        fn repeat_keyed(&self) -> bool {
            self.0.lock().unwrap().repeat_keyed()
        }
        fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
            self.0.lock().unwrap().resumed(id, prompt, ok);
        }
        fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
            let mut g = self.0.lock().unwrap();
            CacheStore::saved_ptr(&mut *g, id)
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
        fn message_starts_scope(&self) -> Vec<u32> {
            self.0.lock().unwrap().message_starts_scope()
        }
        fn set_message_starts_scope(&mut self, starts: &[u32]) {
            self.0.lock().unwrap().set_message_starts_scope(starts);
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
                prompt, born, at, owner, starts, spans, images, frame, salt, continuation,
                request_gen,
            )
        }
        fn entry_at(&self, id: u64) -> u32 {
            self.0.lock().unwrap().entry_at(id)
        }
    }


    #[derive(Clone, Default)]
    struct Boxed(Arc<StdMutex<BoxInner>>);

    #[derive(Default)]
    struct BoxInner {
        tokens: Vec<u32>,
        cached: Option<u32>,
        done: Option<Reason>,
    }

    impl Boxed {
        fn new() -> Boxed {
            Boxed::default()
        }
        fn wait(&self) -> Reason {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
            loop {
                if let Some(r) = self.0.lock().unwrap().done {
                    return r;
                }
                assert!(std::time::Instant::now() < until, "ReplyNeverFinished");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        fn tokens(&self) -> Vec<u32> {
            self.0.lock().unwrap().tokens.clone()
        }
        fn cached(&self) -> Option<u32> {
            self.0.lock().unwrap().cached
        }
    }

    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.0.lock().unwrap();
            match e {
                Event::Prefilled(c) => g.cached = Some(c),
                Event::Tokens(t) => g.tokens.extend_from_slice(t),
                Event::Finished(f) => g.done = Some(f.reason),
                _ => {}
            }
        }
    }

    fn frame_key(images: &[Image<'_>]) -> u32 {
        images[0].gw
    }

    fn frame_cache(repeats: bool, keyed: bool) {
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
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, target, clock);
        let store = Arc::new(StdMutex::new(Store::new(
            FrameSnaps,
            Rules {
                min_gap: 4,
                min_prompt: 0,
                lookahead: if repeats { 1 } else { 0 },
                repeat_min: if repeats { 1 } else { 0 },
                repeat_keyed: keyed,
                ..Rules::default()
            },
            1 << 20,
        )));
        let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
            .with_cache(Box::new(SharedTest(Arc::clone(&store))))
            .with_frame_key(frame_key)
            .start();

        // prompt ids 3..5 are one image's placeholders (token 9); cache_key
        // holds ids derived from each image's content
        let t1 = [3u32, 1, 9, 9, 9, 9, 2, 6, 5, 3];
        let mut key_a = t1;
        for (k, w) in key_a.iter_mut().enumerate().take(6).skip(2) {
            *w = 0x8000_0000 + k as u32;
        }
        let image_a = [tensorfold_engine::Image {
            pixels: &[],
            gh: 1,
            gw: 1,
            at: 2,
            tokens: 4,
            hash: 42,
            ..tensorfold_engine::Image::default()
        }];
        let image_b = [tensorfold_engine::Image {
            pixels: &[],
            gh: 1,
            gw: 2,
            at: 2,
            tokens: 4,
            hash: 42,
            ..tensorfold_engine::Image::default()
        }];
        let t1: &'static [u32] = Box::leak(t1.to_vec().into_boxed_slice());
        let key_a: &'static [u32] = Box::leak(key_a.to_vec().into_boxed_slice());
        let image_a: &'static [tensorfold_engine::Image<'static>] =
            Box::leak(vec![image_a[0]].into_boxed_slice());
        let image_b: &'static [tensorfold_engine::Image<'static>] =
            Box::leak(vec![image_b[0]].into_boxed_slice());
        let history_len = if repeats { 0 } else { 8 };
        let submit = |id: u64, images: &'static [tensorfold_engine::Image<'static>], b: &Boxed| {
            host.submit(
                id,
                Box::new(Request {
                    prompt: t1,
                    max_tokens: 6,
                    history_len,
                    cache_key: key_a,
                    images,
                    ..Request::default()
                }),
                Box::new(b.clone()),
            )
            .expect("the queue");
        };

        let b1 = Boxed::new();
        submit(1, image_a, &b1);
        assert_eq!(Reason::Length, b1.wait());
        assert_eq!(
            store.lock().unwrap().entries.len(),
            if repeats { 0 } else { 1 }
        ); // image A's state at 8, past its image
        // The same content key under another frame must miss the first frame's state.
        let b2 = Boxed::new();
        submit(2, image_b, &b2);
        assert_eq!(Reason::Length, b2.wait());
        assert_eq!(b2.cached(), Some(0));
        if repeats {
            assert_eq!(store.lock().unwrap().entries.len(), 0);
        }
        // Returning to the first frame resumes its own state, or records its
        // first repeated prompt.
        let b3 = Boxed::new();
        submit(3, image_a, &b3);
        assert_eq!(Reason::Length, b3.wait());
        assert_eq!(b3.cached(), Some(if repeats { 0 } else { 8 }));
        if repeats && !keyed {
            assert_eq!(store.lock().unwrap().entries.len(), 0);
            assert_eq!(store.lock().unwrap().repeat_log.keys.len(), 0); // raw prompts only, as before
        }
        if repeats && keyed {
            assert_eq!(store.lock().unwrap().entries.len(), 1);
            let b4 = Boxed::new();
            submit(4, image_a, &b4);
            assert_eq!(Reason::Length, b4.wait());
            assert_eq!(b4.cached(), Some(9));
            assert_eq!(b1.tokens(), b4.tokens());
        }
        host.stop();
    }

    /// Mirrors `lane_host_frame_test.zig:12`.
    #[test]
    fn frame_cache_identical_image_content_under_another_frame_cannot_resume_its_cached_state() {
        frame_cache(false, false);
    }

    /// Mirrors `lane_host_frame_test.zig:17`.
    #[test]
    fn frame_cache_image_repeats_use_the_effective_key_and_preserve_output_tokens() {
        frame_cache(true, true);
    }

    /// Mirrors `lane_host_frame_test.zig:22`.
    #[test]
    fn frame_cache_image_repeats_stay_out_of_the_repeat_log_unless_the_family_keys_them() {
        frame_cache(true, false);
    }
}
