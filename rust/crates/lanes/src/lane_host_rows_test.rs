//! A lane host's kept states on disk: written while idle, finished on a stop,
//! read back by the next host, asked about.
//!
//! Port of `zig/src/core/lane_host_rows_test.zig` (338 lines): all four walks
//! (idle/stop persistence and the next host's resume, a host serving a turn
//! while its disk writer is blocked, a spill-only host waking with its RAM
//! conversation on disk, and idle age expiry in both writer modes), over a
//! `Send` rows-snapshot family local to this test (upstream's fake-backed
//! `Snaps`; the expiry walk's `rows_fake.Fake` is not `Send` behind the port's
//! `CacheStore`, so the same `Snaps` family stands in for its image).

#[cfg(test)]
mod tests {
    use std::cell::UnsafeCell;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    use crate::backend::FixedClock;
    use crate::cache_modes::Span;
    use crate::config::{Config, Model};
    use crate::fake::{self, Fake};
    use crate::lane_host::LaneHost;
    use crate::prompt_cache::{CacheStore, Lookup, Rules, Saved, Snapshots, Store, StoreError};
    use crate::rows_ask::{Ask, Op, Queued};
    use crate::rows_async_fixture::Gate;
    use crate::rows_io::nap;
    use crate::rows_prefetch::{self, Prefetch};
    use crate::rows_read::ResumeFrom;
    use crate::rows_store::{Error as RowsError, Options, RowsImage, Spill};
    use crate::rows_test_wait as waits;
    use crate::stream::Stream;
    use tensorfold_core::rows_chain::Name;
    use tensorfold_core::rows_image::{Part, Range};
    use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

    /// A kept state's image: its tokens as one row a token (upstream Snaps).
    struct SavedState {
        tokens: UnsafeCell<Vec<u32>>,
    }

    // Safety: Saved is moved between the cache and the engine thread but only
    // one thread touches its tokens at a time (the engine thread); rows disk
    // writes gather on the engine thread, reads scatter on the engine thread.
    unsafe impl Send for SavedState {}

    /// The fake snapshot family (upstream's `Snaps` struct): its save copies the
    /// stream's prompt prefix, its rows image is one 4-byte row a token.
    #[derive(Clone, Copy, Default)]
    struct Snaps;

    fn flat_bytes(tokens: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(tokens.len() * 4);
        for t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    fn unflat_bytes(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect()
    }

    impl Snapshots for Snaps {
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
            // Safety: the host's keep hook passes the job's live, boxed stream
            // pointer (lane_host.rs's mark hook).
            let stream = unsafe { &*(owner as *const Stream<'static>) };
            let prompt = stream.prompt();
            let n = at as usize;
            if n > prompt.len() {
                return Err(StoreError::CopyFailed);
            }
            Ok(Box::new(SavedState {
                tokens: UnsafeCell::new(prompt[..n].to_vec()),
            }))
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            // The fake backend restores itself from saved_ptr (upstream
            // `error.BackendRestores`).
            Err(StoreError::CopyFailed)
        }

        fn drop_saved(&mut self, _saved: Saved) {}

        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
            let s = saved
                .downcast_ref::<SavedState>()
                .expect("the test family's saved state");
            // Safety: UnsafeCell is repr(transparent) over its Vec; the engine
            // thread reads the Vec through this pointer while it is live.
            unsafe { &mut *s.tokens.get() as *mut Vec<u32> as *mut core::ffi::c_void }
        }

        fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
            Some(self)
        }
    }

    impl RowsImage for Snaps {
        fn parts(&mut self, at: u32) -> Result<Vec<Part>, RowsError> {
            Ok(vec![Part {
                bytes: u64::from(at) * 4,
                row: 4,
                per: 1,
                window: 0,
            }])
        }

        fn gather(
            &mut self,
            saved: &Saved,
            ranges: &[Range],
            out: &mut [u8],
        ) -> Result<(), RowsError> {
            let s = saved
                .downcast_ref::<SavedState>()
                .ok_or(RowsError::RowsRead)?;
            // Safety: the engine thread's own saved state, not mutably borrowed.
            let flat = flat_bytes(unsafe { &*s.tokens.get() });
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > flat.len() || o + len > out.len() {
                    return Err(RowsError::RowsRead);
                }
                out[o..o + len].copy_from_slice(&flat[off..off + len]);
                o += len;
            }
            Ok(())
        }

        fn blank(&mut self, at: u32) -> Result<Saved, RowsError> {
            Ok(Box::new(SavedState {
                tokens: UnsafeCell::new(vec![0u32; at as usize]),
            }))
        }

        fn scatter(
            &mut self,
            saved: &Saved,
            ranges: &[Range],
            input: &[u8],
        ) -> Result<(), RowsError> {
            let s = saved
                .downcast_ref::<SavedState>()
                .ok_or(RowsError::RowsRead)?;
            let tokens = unsafe { &mut *s.tokens.get() };
            let mut flat = flat_bytes(tokens);
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > flat.len() || o + len > input.len() {
                    return Err(RowsError::RowsRead);
                }
                flat[off..off + len].copy_from_slice(&input[o..o + len]);
                o += len;
            }
            *tokens = unflat_bytes(&flat);
            Ok(())
        }
    }

    /// A family whose save needs no live stream (the expiry walk's direct
    /// `Store::keep`); its state's tokens are the prompt set beforehand.
    #[derive(Clone)]
    struct IdleSnaps {
        prompt: Arc<Mutex<Vec<u32>>>,
    }

    impl IdleSnaps {
        fn new() -> IdleSnaps {
            IdleSnaps {
                prompt: Arc::new(Mutex::new(Vec::new())),
            }
        }
        fn set(&self, prompt: &[u32]) {
            *self.prompt.lock().unwrap() = prompt.to_vec();
        }
    }

    impl Snapshots for IdleSnaps {
        fn bytes(&self, at: u32) -> u64 {
            64 + 4 * u64::from(at)
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<Saved, StoreError> {
            let p = self.prompt.lock().unwrap();
            let n = at as usize;
            if n > p.len() {
                return Err(StoreError::CopyFailed);
            }
            Ok(Box::new(SavedState {
                tokens: UnsafeCell::new(p[..n].to_vec()),
            }))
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
        fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
            Some(self)
        }
    }

    impl RowsImage for IdleSnaps {
        fn parts(&mut self, at: u32) -> Result<Vec<Part>, RowsError> {
            Ok(vec![Part {
                bytes: u64::from(at) * 4,
                row: 4,
                per: 1,
                window: 0,
            }])
        }
        fn gather(
            &mut self,
            saved: &Saved,
            ranges: &[Range],
            out: &mut [u8],
        ) -> Result<(), RowsError> {
            let s = saved
                .downcast_ref::<SavedState>()
                .ok_or(RowsError::RowsRead)?;
            let flat = flat_bytes(unsafe { &*s.tokens.get() });
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > flat.len() || o + len > out.len() {
                    return Err(RowsError::RowsRead);
                }
                out[o..o + len].copy_from_slice(&flat[off..off + len]);
                o += len;
            }
            Ok(())
        }
        fn blank(&mut self, at: u32) -> Result<Saved, RowsError> {
            Ok(Box::new(SavedState {
                tokens: UnsafeCell::new(vec![0u32; at as usize]),
            }))
        }
        fn scatter(
            &mut self,
            saved: &Saved,
            ranges: &[Range],
            input: &[u8],
        ) -> Result<(), RowsError> {
            let s = saved
                .downcast_ref::<SavedState>()
                .ok_or(RowsError::RowsRead)?;
            let tokens = unsafe { &mut *s.tokens.get() };
            let mut flat = flat_bytes(tokens);
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > flat.len() || o + len > input.len() {
                    return Err(RowsError::RowsRead);
                }
                flat[off..off + len].copy_from_slice(&input[o..o + len]);
                o += len;
            }
            *tokens = unflat_bytes(&flat);
            Ok(())
        }
    }

    /// The test's shared store handle for the host's type-erased cache,
    /// delegating every seam to the concrete `Store<F>` (upstream keeps the
    /// store and rows pointers beside the host).
    struct SharedStore<F: Snapshots + Send + Clone + 'static>(Arc<Mutex<Store<F>>>);

    impl<F: Snapshots + Send + Clone + 'static> CacheStore for SharedStore<F> {
        fn lookup_rewind(
            &mut self,
            prompt: &[u32],
            history_len: u32,
            rewind_len: u32,
            shared: &[u32],
            starts: &[u32],
        ) -> Lookup {
            let mut g = self.0.lock().unwrap();
            CacheStore::lookup_rewind(&mut *g, prompt, history_len, rewind_len, shared, starts)
        }
        fn keep(
            &mut self,
            prompt: &[u32],
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
        ) -> bool {
            self.0
                .lock()
                .unwrap()
                .keep(prompt, at, owner, starts, &[])
        }
        fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
            self.0.lock().unwrap().resumed(id, prompt, ok);
        }
        fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
            let mut g = self.0.lock().unwrap();
            CacheStore::saved_ptr(&mut *g, id)
        }
        fn entry_at(&self, id: u64) -> u32 {
            CacheStore::entry_at(&*self.0.lock().unwrap(), id)
        }
        fn clear(&mut self) {
            CacheStore::clear(&mut *self.0.lock().unwrap());
        }
        fn counts_kept(&self) -> u64 {
            self.0.lock().unwrap().counts.kept
        }
        fn report(&mut self, prompt: usize, from: u32, kept: u64, now: i128) {
            self.0.lock().unwrap().report(prompt, from, kept, now);
        }
        fn fetch_disk_present(&self) -> bool {
            CacheStore::fetch_disk_present(&*self.0.lock().unwrap())
        }
        fn fetch_sweep(&mut self, named: &dyn Fn(Name) -> bool) {
            CacheStore::fetch_sweep(&mut *self.0.lock().unwrap(), named);
        }
        fn fetch_ensure(&mut self, notify: rows_prefetch::Notify) -> Option<Arc<Prefetch>> {
            CacheStore::fetch_ensure(&mut *self.0.lock().unwrap(), notify)
        }
        fn fetch_reap(&mut self) {
            CacheStore::fetch_reap(&mut *self.0.lock().unwrap());
        }
        fn fetch_writing(
            &mut self,
            prompt: &[u32],
            starts: &[u32],
            spans: &[Span],
        ) -> Option<Name> {
            CacheStore::fetch_writing(&mut *self.0.lock().unwrap(), prompt, starts, spans)
        }
        fn fetch_start(
            &mut self,
            f: &Prefetch,
            prompt: &[u32],
            starts: &[u32],
            spans: &[Span],
        ) -> Option<Name> {
            CacheStore::fetch_start(&mut *self.0.lock().unwrap(), f, prompt, starts, spans)
        }
        fn fetch_worker_names(&self, name: Name) -> bool {
            CacheStore::fetch_worker_names(&*self.0.lock().unwrap(), name)
        }
        fn fetch_prefetch(&self) -> Option<Arc<Prefetch>> {
            CacheStore::fetch_prefetch(&*self.0.lock().unwrap())
        }
        fn rows_step(&mut self, budget_ns: i128) -> bool {
            CacheStore::rows_step(&mut *self.0.lock().unwrap(), budget_ns)
        }
        fn rows_drain(&mut self, deadline: i128) -> usize {
            CacheStore::rows_drain(&mut *self.0.lock().unwrap(), deadline)
        }
        fn rows_prefilled(&mut self, tokens: usize, ns: i128) {
            CacheStore::rows_prefilled(&mut *self.0.lock().unwrap(), tokens, ns);
        }
        fn rows_expiry_due(&self) -> bool {
            CacheStore::rows_expiry_due(&*self.0.lock().unwrap())
        }
        fn rows_expire(&mut self, force: bool) {
            CacheStore::rows_expire(&mut *self.0.lock().unwrap(), force);
        }
        fn rows_ready(&self) -> bool {
            CacheStore::rows_ready(&*self.0.lock().unwrap())
        }
        fn rows_sync_writes(&self) -> bool {
            CacheStore::rows_sync_writes(&*self.0.lock().unwrap())
        }
        fn rows_flush(&mut self, deadline: i128) -> usize {
            CacheStore::rows_flush(&mut *self.0.lock().unwrap(), deadline)
        }
        fn imprint_answer(&mut self, ask: &mut Ask, keys: crate::rows_ask::Keys, decoded: bool) {
            let mut g = self.0.lock().unwrap();
            CacheStore::imprint_answer(&mut *g, ask, keys, decoded);
        }
        fn scopes_clear(&mut self) {
            CacheStore::scopes_clear(&mut *self.0.lock().unwrap());
        }
        fn scopes_deinit(&mut self) {
            CacheStore::scopes_deinit(&mut *self.0.lock().unwrap());
        }
        fn scope_count(&self) -> usize {
            CacheStore::scope_count(&*self.0.lock().unwrap())
        }
    }

    #[derive(Clone, Default)]
    struct BoxSink {
        inner: Arc<Mutex<BoxInner>>,
    }

    #[derive(Default)]
    struct BoxInner {
        tokens: Vec<u32>,
        cached: Option<u32>,
        done: Option<Reason>,
        message: String,
    }

    impl BoxSink {
        fn new() -> BoxSink {
            BoxSink::default()
        }
        fn wait(&self) -> Reason {
            let end = crate::rows_io::now_ns() + 30_000_000_000;
            loop {
                if let Some(r) = self.inner.lock().unwrap().done {
                    return r;
                }
                assert!(crate::rows_io::now_ns() < end, "RequestTimedOut");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        fn cached(&self) -> Option<u32> {
            self.inner.lock().unwrap().cached
        }
        fn tokens(&self) -> Vec<u32> {
            self.inner.lock().unwrap().tokens.clone()
        }
        fn done(&self) -> Option<Reason> {
            self.inner.lock().unwrap().done
        }
    }

    impl EventSink for BoxSink {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut b = self.inner.lock().unwrap();
            match e {
                Event::Prefilled(c) => b.cached = Some(c),
                Event::Tokens(t) => b.tokens.extend_from_slice(t),
                Event::Finished(f) => {
                    b.done = Some(f.reason);
                    b.message = f.message;
                }
                _ => {}
            }
        }
    }

    fn prompt(n: u32) -> Vec<u32> {
        (0..700u32)
            .map(|i| ((u64::from(i) * 7919 + u64::from(n)) % 997) as u32)
            .collect()
    }

    fn leaked(p: &[u32]) -> &'static [u32] {
        Box::leak(p.to_vec().into_boxed_slice())
    }

    /// One host over the fake backend with a prompt cache and a rows store under
    /// `root`; `check` runs against the started host.
    fn session<F: FnOnce(&Arc<LaneHost>, &Arc<Mutex<Store<Snaps>>>)>(
        root: &str,
        spill: Spill,
        synchronous: bool,
        lookahead: u32,
        check: F,
    ) {
        let model = Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        };
        let cfg: &'static Config =
            Box::leak(Box::new(Config::new(&model, 8, 7).expect("the pinned shape")));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, target, clock);
        let mut store = Store::new(
            Snaps,
            Rules {
                lookahead,
                min_gap: 4,
                min_prompt: 0,
                ..Rules::default()
            },
            1 << 20,
        );
        let opts = Options {
            root: root.to_string(),
            identity: 5,
            cap: 1 << 30,
            floor: 0,
            daily: 1 << 30,
            lookahead,
            spill,
            sync_writes: synchronous,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        };
        let rows = crate::rows_store::Rows::open(&mut store.family, opts)
            .expect("the rows store opens");
        store.disk = Some(rows);
        let store = Arc::new(Mutex::new(store));
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore(Arc::clone(&store))))
        .start();
        check(&host, &store);
        host.stop();
        store.lock().unwrap().clear();
    }

    fn ask_where(host: &Arc<LaneHost>, prompt: &[u32], spans: Vec<Span>) -> (bool, u32, u32, ResumeFrom, bool) {
        let mut a = Ask::new(Op::Where);
        a.prompt = prompt.to_vec();
        a.spans = spans;
        let q = Queued::new(a);
        assert!(host.imprint_ask(q.clone()));
        assert!(q.wait(5000), "AskTimedOut");
        let a = q.lock();
        (a.disk, a.out.disk, a.out.ram, a.out.from, a.done.load(Ordering::Acquire))
    }

    /// Mirrors `lane_host_rows_test.zig:118  test "a host writes its kept
    /// states while idle and on its stop; the next host resumes from disk, its
    /// reply unchanged"`.
    #[test]
    fn lane_host_rows_writes_while_idle_and_on_stop_and_the_next_host_resumes_equal() {
        let root = std::env::temp_dir().join(format!("tf-host-rows-{}", std::process::id()));
        let root_s = root.to_string_lossy().into_owned();
        let _ = std::fs::remove_dir_all(&root);
        let mut first = vec![0u32; 706];
        session(&root_s, Spill::Off, false, 0, |host, _store| {
            let p = prompt(1);
            let sink = BoxSink::new();
            let req = Box::new(Request {
                prompt: leaked(&p),
                max_tokens: 6,
                history_len: 600,
                ..Request::default()
            });
            host.submit(1, req, Box::new(sink.clone())).expect("the queue");
            assert_eq!(Reason::Length, sink.wait());
            first[..700].copy_from_slice(&p);
            let tokens = sink.tokens();
            first[700..706].copy_from_slice(&tokens[..6]);
            let mut waited = 0usize;
            loop {
                assert!(waited < 500, "StateNotWritten");
                waited += 1;
                let (disk, out_disk, ..) = ask_where(host, &first, Vec::new());
                let _ = disk;
                if out_disk == 600 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            // another conversation: kept, not yet written when the host stops
            let p2 = prompt(2);
            let b2 = BoxSink::new();
            let req2 = Box::new(Request {
                prompt: leaked(&p2),
                max_tokens: 2,
                history_len: 650,
                ..Request::default()
            });
            host.submit(2, req2, Box::new(b2.clone())).expect("the queue");
            assert_eq!(Reason::Length, b2.wait());
        });
        session(&root_s, Spill::Off, false, 0, |host, store| {
            assert_eq!(2, store.lock().unwrap().disk.as_ref().unwrap().states.len());
            // this host keys no spans, so an ask that names one still finds the state
            let (_, spanned_disk, ..) = ask_where(host, &first, vec![[100, 110]]);
            assert_eq!(600, spanned_disk);
            let (disk, out_disk, out_ram, from, done) =
                ask_where(host, &first, Vec::new());
            assert!(done && disk && out_disk == 600 && out_ram == 0);
            assert_eq!(ResumeFrom::Disk, from);
            let b = BoxSink::new();
            let req = Box::new(Request {
                prompt: leaked(&first),
                max_tokens: 8,
                history_len: 704,
                ..Request::default()
            });
            host.submit(3, req, Box::new(b.clone())).expect("the queue");
            assert_eq!(Reason::Length, b.wait());
            assert_eq!(Some(600), b.cached());
            // the fake's tokens read the whole history: a wrong row changes them
            let mut history = first.clone();
            for t in b.tokens() {
                let want = fake::next(&history, None, history.len() as u64);
                assert_eq!(want, t);
                history.push(t);
            }
            let gone = Queued::new(Ask::new(Op::Forget));
            assert!(host.imprint_ask(gone.clone()));
            assert!(gone.wait(5000));
            let a = gone.lock();
            let r = store.lock().unwrap();
            let disk = r.disk.as_ref().unwrap();
            assert!(a.freed > 0 && disk.states.is_empty() && disk.blocks.is_empty());
            drop(a);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `lane_host_rows_test.zig:185  test "rows I/O: a host serves
    /// another turn while its disk writer is blocked"`.
    #[test]
    fn lane_host_rows_serves_another_turn_while_its_disk_writer_is_blocked() {
        let tmp = std::env::temp_dir();
        let root = tmp.join(format!("tf-host-io-{}", std::process::id()));
        let root_s = root.to_string_lossy().into_owned();
        let _ = std::fs::remove_dir_all(&root);
        session(&root_s, Spill::Off, false, 0, |host, store| {
            let gate = Gate::default();
            {
                let mut g = store.lock().unwrap();
                let r = g.disk.as_mut().expect("the rows tier");
                r.file_io = gate.io();
            }
            let first = BoxSink::new();
            let second = BoxSink::new();
            let result;
            {
                let p = prompt(31);
                let req = Box::new(Request {
                    prompt: leaked(&p),
                    max_tokens: 6,
                    history_len: 600,
                    ..Request::default()
                });
                host.submit(31, req, Box::new(first.clone())).expect("the queue");
                Gate::wait(&gate.entered).expect("the gate was entered");
                let q = prompt(32);
                let next = Box::new(Request {
                    prompt: leaked(&q),
                    max_tokens: 6,
                    history_len: 600,
                    ..Request::default()
                });
                host.submit(32, next, Box::new(second.clone())).expect("the queue");
                let end = waits::deadline();
                let mut done = None;
                while crate::rows_io::now_ns() < end {
                    done = second.done();
                    if done.is_some() {
                        break;
                    }
                    nap();
                }
                result = done;
                gate.release.store(true, Ordering::Release);
            }
            let r1 = first.wait();
            let r2 = second.wait();
            assert_eq!(Some(Reason::Length), result);
            assert_eq!(Reason::Length, r1);
            assert_eq!(Reason::Length, r2);
            assert_eq!(6, second.tokens().len());
            host.drain();
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `lane_host_rows_test.zig:228  test "rows close: a spill-only host
    /// wakes with its RAM conversation on disk and replies exactly as a fresh
    /// host"`.
    #[test]
    fn lane_host_rows_spill_only_host_wakes_with_its_ram_conversation_on_disk() {
        let tmp = std::env::temp_dir();
        let root = tmp.join(format!("tf-host-wake-{}", std::process::id()));
        let root_s = root.to_string_lossy().into_owned();
        let fresh = format!("{root_s}-fresh");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&fresh);
        let history = Arc::new(Mutex::new(vec![0u32; 706]));
        let resumed = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let history = Arc::clone(&history);
            session(&root_s, Spill::Evicted, false, 0, move |host, _store| {
                let p = prompt(71);
                let b = BoxSink::new();
                let req = Box::new(Request {
                    prompt: leaked(&p),
                    max_tokens: 6,
                    history_len: 600,
                    ..Request::default()
                });
                host.submit(71, req, Box::new(b.clone())).expect("the queue");
                assert_eq!(Reason::Length, b.wait());
                let mut h = history.lock().unwrap();
                h[..700].copy_from_slice(&p);
                let tokens = b.tokens();
                h[700..706].copy_from_slice(&tokens[..6]);
                let (disk, out_disk, out_ram, ..) = ask_where(host, &h, Vec::new());
                let _ = disk;
                assert_eq!(600, out_ram);
                assert_eq!(0, out_disk);
            });
        }
        let turn = |host: &Arc<LaneHost>, store: &Arc<Mutex<Store<Snaps>>>, wake: bool, history: &Arc<Mutex<Vec<u32>>>, resumed: &Arc<Mutex<Vec<u32>>>| {
            let b = BoxSink::new();
            let prompt = history.lock().unwrap().clone();
            let req = Box::new(Request {
                prompt: leaked(&prompt),
                max_tokens: 8,
                history_len: 704,
                ..Request::default()
            });
            host.submit(72, req, Box::new(b.clone())).expect("the queue");
            assert_eq!(Reason::Length, b.wait());
            assert_eq!(Some(if wake { 600 } else { 0 }), b.cached());
            let reads = store
                .lock()
                .unwrap()
                .disk
                .as_ref()
                .unwrap()
                .counts
                .reads;
            assert_eq!(if wake { 1 } else { 0 }, reads);
            if wake {
                *resumed.lock().unwrap() = b.tokens();
            } else {
                assert_eq!(*resumed.lock().unwrap(), b.tokens());
            }
        };
        {
            let (history, resumed) = (Arc::clone(&history), Arc::clone(&resumed));
            session(&root_s, Spill::Evicted, false, 0, move |host, store| {
                assert_eq!(1, store.lock().unwrap().disk.as_ref().unwrap().states.len());
                turn(host, store, true, &history, &resumed);
            });
        }
        {
            let (history, resumed) = (Arc::clone(&history), Arc::clone(&resumed));
            session(&fresh, Spill::Evicted, false, 0, move |host, store| {
                turn(host, store, false, &history, &resumed);
            });
        }
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&fresh);
    }

    /// Mirrors `lane_host_rows_test.zig:278  test "spill age idle: actual idle
    /// turns expire with no writer work or imprint ask, in both modes"`.
    #[test]
    fn lane_host_rows_idle_turns_expire_aged_states_in_both_writer_modes() {
        for sync in [true, false] {
            let tmp = std::env::temp_dir();
            let root = tmp.join(format!(
                "tf-host-expiry-{}-{}",
                if sync { "sync" } else { "async" },
                std::process::id()
            ));
            let root_s = root.to_string_lossy().into_owned();
            let _ = std::fs::remove_dir_all(&root);
            let model = Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Model::default()
            };
            let cfg: &'static Config =
                Box::leak(Box::new(Config::new(&model, 8, 7).expect("the pinned shape")));
            let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
            let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
            let core = crate::engine::Engine::init(cfg, target, clock);
            let image = IdleSnaps::new();
            let tokens = prompt(91);
            image.set(&tokens);
            let mut store = Store::new(
                image.clone(),
                Rules {
                    lookahead: 1,
                    min_gap: 1,
                    min_prompt: 0,
                    ..Rules::default()
                },
                1 << 20,
            );
            let opts = Options {
                root: root_s.clone(),
                identity: 5,
                cap: 1 << 30,
                floor: 0,
                daily: 1 << 30,
                sync_writes: sync,
                lookahead: 1,
                cadence: Some(crate::rows_cadence::Policy::default()),
                ..Options::default()
            };
            let rows = crate::rows_store::Rows::open(&mut store.family, opts)
                .expect("the rows store opens");
            store.disk = Some(rows);
            assert_eq!(sync, store.disk.as_ref().unwrap().sync_writes);
            assert!(store.keep(&tokens, 300, std::ptr::null_mut(), &[], &[]));
            waits::published(&mut store).expect("the state publishes");
            assert_eq!(1, store.disk.as_ref().unwrap().states.len());
            {
                let g = store.disk.as_mut().unwrap();
                g.states[0].written_s = Some(1);
                g.max_age_s = 3600;
                g.next_expiry = 0;
            }
            let name = store.disk.as_ref().unwrap().states[0].name;
            let hex = tensorfold_core::rows_chain::hex(&name);
            let hex_s = std::str::from_utf8(&hex).expect("hex");
            let path = format!("{}/{hex_s}.st", store.disk.as_ref().unwrap().dir);
            assert!(std::path::Path::new(&path).exists());
            assert!(!store.rows_ready());
            let store = Arc::new(Mutex::new(store));
            let host = LaneHost::new(
                core,
                Info {
                    lanes: 2,
                    ..Info::default()
                },
            )
            .with_cache(Box::new(SharedStore(Arc::clone(&store))));
            let worked = host.idle_turn();
            assert!(worked);
            {
                let g = store.lock().unwrap();
                assert_eq!(0, g.disk.as_ref().unwrap().states.len());
                assert!(!std::path::Path::new(&path).exists());
                assert!(g.disk.as_ref().unwrap().next_expiry > 0);
            }
            assert!(!host.idle_turn());
            {
                let mut g = store.lock().unwrap();
                let disk = g.disk.as_mut().unwrap();
                disk.max_age_s = 0;
                disk.next_expiry = 0;
            }
            assert!(!host.idle_turn());
            drop(host);
            store.lock().unwrap().clear();
            drop(store);
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// The host's ask queue is refused while closing and answered as having no
    /// states at stop (upstream's `rows_host.ask` / `close` semantics).
    #[test]
    fn lane_host_rows_ask_refuses_after_stop_and_close_answers_waiting_asks() {
        let root = std::env::temp_dir().join(format!("tf-host-askclose-{}", std::process::id()));
        let root_s = root.to_string_lossy().into_owned();
        let _ = std::fs::remove_dir_all(&root);
        let model = Model::default();
        let cfg: &'static Config =
            Box::leak(Box::new(Config::new(&model, 1, 0).expect("the test config")));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, target, clock);
        let mut store = Store::new(
            Snaps,
            Rules {
                min_gap: 4,
                min_prompt: 0,
                ..Rules::default()
            },
            1 << 20,
        );
        let opts = Options {
            root: root_s.clone(),
            identity: 5,
            cap: 1 << 30,
            floor: 0,
            daily: 1 << 30,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        };
        let rows = crate::rows_store::Rows::open(&mut store.family, opts)
            .expect("the rows store opens");
        store.disk = Some(rows);
        let store = Arc::new(Mutex::new(store));
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore(Arc::clone(&store))));
        // before start: the queue accepts, close answers it unanswered
        let q = Queued::new(Ask::new(Op::ImportState));
        assert!(host.imprint_ask(q.clone()));
        host.stop();
        assert!(q.done());
        assert_eq!(Some("HandoverUnanswered"), q.lock().failed.as_deref());
        assert!(!host.imprint_ask(Queued::new(Ask::new(Op::Where))));
        // host without a cache refuses a flush at once
        let model = Model::default();
        let cfg2: &'static Config =
            Box::leak(Box::new(Config::new(&model, 1, 0).expect("the test config")));
        let target2: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock2: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core2 = crate::engine::Engine::init(cfg2, target2, clock2);
        let bare = LaneHost::new(core2, Info::default());
        assert!(!bare.imprint_ask(Queued::new(Ask::new(Op::Flush))));
        drop(host);
        store.lock().unwrap().clear();
        let _ = std::fs::remove_dir_all(&root);
    }
}
