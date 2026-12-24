//! A lane host reads a returning conversation's disk state ahead while another
//! stream decodes (fake backend).
//!
//! Port of `zig/src/core/lane_host_fetch_test.zig` (279 lines): both walks and
//! their helpers, over a `Send` rows-snapshot family local to this test.

#[cfg(test)]
mod tests {
    use std::cell::UnsafeCell;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::{self, Fake};
    use crate::lane_host::LaneHost;
    use crate::prompt_cache::{
        CacheStore, Lookup, Rules, Saved, Snapshots, Store, StoreError,
    };
    use crate::rows_io::nap;
    use crate::rows_prefetch::{self, Limits, Prefetch, Read};
    use crate::rows_store::{self, Error as RowsError, Options, RowsImage, Spill};
    use crate::stream::Stream;
    use crate::cache_modes::Span;
    use tensorfold_core::rows_chain::Name;
    use tensorfold_core::rows_image::{Part, Range};
    use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static GATE_OPEN: AtomicBool = AtomicBool::new(false);
    static GATE_ENTERED: AtomicU32 = AtomicU32::new(0);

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

    /// The test's shared store handle for the host's type-erased cache.
    #[derive(Clone)]
    struct SharedCache(Arc<Mutex<Store<Snaps>>>);

    impl CacheStore for SharedCache {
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
            let mut g = self.0.lock().unwrap();
            CacheStore::keep(&mut *g, prompt, at, owner, starts)
        }

        fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
            self.0.lock().unwrap().resumed(id, prompt, ok);
        }

        fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
            let mut g = self.0.lock().unwrap();
            CacheStore::saved_ptr(&mut *g, id)
        }

        fn entry_at(&self, id: u64) -> u32 {
            let g = self.0.lock().unwrap();
            CacheStore::entry_at(&*g, id)
        }

        fn clear(&mut self) {
            self.0.lock().unwrap().clear();
        }

        fn counts_kept(&self) -> u64 {
            self.0.lock().unwrap().counts.kept
        }

        fn fetch_disk_present(&self) -> bool {
            CacheStore::fetch_disk_present(&*self.0.lock().unwrap())
        }

        fn fetch_sweep(&mut self, named: &dyn Fn(Name) -> bool) {
            CacheStore::fetch_sweep(&mut *self.0.lock().unwrap(), named);
        }

        fn fetch_ensure(
            &mut self,
            notify: rows_prefetch::Notify,
        ) -> Option<Arc<Prefetch>> {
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
            CacheStore::fetch_start(
                &mut *self.0.lock().unwrap(),
                f,
                prompt,
                starts,
                spans,
            )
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
    }

    /// What a returning turn saw: its reply, where it resumed, how it ended,
    /// and the reads ahead.
    #[derive(Clone, Copy, Debug)]
    struct Seen {
        tokens: [u32; 8],
        n: usize,
        cached: Option<u32>,
        reason: Reason,
        counts: rows_prefetch::Counts,
        reads: u64,
    }

    impl Default for Seen {
        fn default() -> Seen {
            Seen {
                tokens: [0; 8],
                n: 0,
                cached: None,
                reason: Reason::Failed,
                counts: rows_prefetch::Counts::default(),
                reads: 0,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        Off,
        On,
        Cancelled,
    }

    fn prompt(n: u32) -> Vec<u32> {
        (0..700u32)
            .map(|i| (i * 7919 + n) % 997)
            .collect()
    }

    struct ReplyInner {
        tokens: Vec<u32>,
        cached: Option<u32>,
        done: Option<Reason>,
        progress: Option<Arc<AtomicBool>>,
    }

    #[derive(Clone)]
    struct Reply {
        inner: Arc<Mutex<ReplyInner>>,
    }

    impl Reply {
        fn new() -> Reply {
            Reply {
                inner: Arc::new(Mutex::new(ReplyInner {
                    tokens: Vec::new(),
                    cached: None,
                    done: None,
                    progress: None,
                })),
            }
        }

        fn arm(&self, gate: Option<Arc<AtomicBool>>) -> usize {
            let mut g = self.inner.lock().unwrap();
            g.progress = gate;
            g.tokens.len()
        }

        fn wait(&self) -> Reason {
            let end = crate::rows_io::now_ns() + 30_000_000_000;
            loop {
                if let Some(r) = self.inner.lock().unwrap().done {
                    return r;
                }
                assert!(crate::rows_io::now_ns() < end, "ReplyTimedOut");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }

        fn read(&self) -> (usize, Option<u32>, Option<Reason>, Vec<u32>) {
            let g = self.inner.lock().unwrap();
            (g.tokens.len(), g.cached, g.done, g.tokens.clone())
        }
    }

    impl EventSink for Reply {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut b = self.inner.lock().unwrap();
            match e {
                Event::Prefilled(c) => b.cached = Some(c),
                Event::Tokens(x) => {
                    b.tokens.extend_from_slice(x);
                    if let Some(g) = &b.progress {
                        g.store(true, Ordering::Release);
                        b.progress = None;
                    }
                }
                Event::Finished(f) => b.done = Some(f.reason),
                _ => {}
            }
        }
    }

    /// The other stream's stop check: a millisecond a token, so it decodes
    /// while the returning request waits, until `done`.
    struct Slow {
        done: Arc<AtomicBool>,
    }

    impl tensorfold_engine::StopCheck for Slow {
        fn should_stop(&mut self, _emitted: &[u32]) -> bool {
            std::thread::sleep(std::time::Duration::from_millis(1));
            self.done.load(Ordering::Acquire)
        }
    }

    /// A reader the test opens, counting the reads that reached it (upstream Gate).
    fn gate_reader(f: &Prefetch, rd: &Read) -> Result<(Vec<u8>, u64), RowsError> {
        GATE_ENTERED.fetch_add(1, Ordering::AcqRel);
        while !GATE_OPEN.load(Ordering::Acquire) {
            nap();
        }
        f.read_files(rd)
    }

    struct OpenGate;
    impl Drop for OpenGate {
        fn drop(&mut self) {
            GATE_OPEN.store(true, Ordering::Release);
        }
    }

    fn wait_flag(flag: &AtomicBool, msg: &str) {
        let end = crate::rows_io::now_ns() + 5_000_000_000;
        while !flag.load(Ordering::Acquire) {
            assert!(crate::rows_io::now_ns() < end, "{msg}");
            nap();
        }
    }

    fn wait_entered() {
        let end = crate::rows_io::now_ns() + 5_000_000_000;
        while GATE_ENTERED.load(Ordering::Acquire) == 0 {
            assert!(crate::rows_io::now_ns() < end, "GateEnteredTimedOut");
            nap();
        }
    }

    fn core_with() -> crate::engine::Engine<'static> {
        let model = Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        };
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(&model, 8, 7).expect("the pinned shape"),
        ));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        crate::engine::Engine::init(cfg, target, clock)
    }

    fn session(root: &str, mode: Option<Mode>, first: &mut [u32; 706], seen: &mut Seen) {
        let snapshots = Snaps;
        let mut store = Store::new(
            snapshots,
            Rules {
                min_gap: 4,
                min_prompt: 0,
                ..Rules::default()
            },
            1 << 20,
        );
        rows_store::attach(
            &mut store,
            Options {
                root: root.to_string(),
                identity: 5,
                cap: 1 << 30,
                floor: 0,
                daily: 1 << 30,
                spill: Spill::Off,
                cadence: Some(crate::rows_cadence::Policy::default()),
                ..Options::default()
            },
        )
        .expect("the rows tier attaches");
        let store = Arc::new(Mutex::new(store));
        let f = match mode {
            None => None,
            Some(m) => {
                let f = {
                    let mut g = store.lock().unwrap();
                    let r = g.disk.as_mut().expect("rows attached");
                    rows_prefetch::make(
                        r,
                        Limits {
                            reads: usize::from(m != Mode::Off),
                            ..Limits::default()
                        },
                    )
                    .expect("a prefetcher")
                };
                f.set_reader(Some(gate_reader));
                Some(f)
            }
        };
        GATE_OPEN.store(mode.is_none() || mode == Some(Mode::Off), Ordering::Release);
        GATE_ENTERED.store(0, Ordering::Release);
        let core = core_with();
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedCache(Arc::clone(&store))))
        .start();
        {
            if let Some(m) = mode {
                returning(&host, m, first, seen);
            } else {
                seed(&host, first, &store);
            }
        }
        host.stop();
        seen.reads = store
            .lock()
            .unwrap()
            .disk
            .as_ref()
            .expect("the rows tier")
            .counts
            .reads;
        if let Some(x) = &f {
            seen.counts = x.snapshot().counts;
        }
        {
            let mut g = store.lock().unwrap();
            g.clear();
        }
        if let Some(x) = f {
            x.stop();
        }
        drop(host);
    }

    /// Turn one of a conversation, its state at 600 written to disk while the
    /// host idles; `first` its prompt and reply.
    fn seed(host: &Arc<LaneHost>, first: &mut [u32; 706], store: &Arc<Mutex<Store<Snaps>>>) {
        let p = prompt(1);
        let p_static: &'static [u32] = Box::leak(p.clone().into_boxed_slice());
        let b = Reply::new();
        let req = Box::new(Request {
            prompt: p_static,
            max_tokens: 6,
            history_len: 600,
            ..Request::default()
        });
        host.submit(1, req, Box::new(b.clone())).expect("the queue");
        assert_eq!(Reason::Length, b.wait());
        first[..700].copy_from_slice(&p);
        let (_, _, _, tokens) = b.read();
        first[700..706].copy_from_slice(&tokens[..6]);
        let end = crate::rows_io::now_ns() + 5_000_000_000;
        loop {
            let written = store
                .lock()
                .unwrap()
                .disk
                .as_ref()
                .expect("the rows tier")
                .states
                .iter()
                .any(|s| s.at == 600);
            if written {
                return;
            }
            assert!(crate::rows_io::now_ns() < end, "NotWritten");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// Another conversation decodes; the first returns, its state on disk, and
    /// waits for its read (or is cancelled).
    fn returning(host: &Arc<LaneHost>, mode: Mode, first: &mut [u32; 706], seen: &mut Seen) {
        let p2 = prompt(2);
        let p2_static: &'static [u32] = Box::leak(p2.into_boxed_slice());
        let slow_done = Arc::new(AtomicBool::new(false));
        let other = Reply::new();
        let req2 = Box::new(Request {
            prompt: p2_static,
            max_tokens: 4000,
            stop: Some(Box::new(Slow {
                done: Arc::clone(&slow_done),
            })),
            ..Request::default()
        });
        host.submit(2, req2, Box::new(other.clone()))
            .expect("the queue");
        struct SlowRelease(Arc<AtomicBool>);
        impl Drop for SlowRelease {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _slow_release = SlowRelease(Arc::clone(&slow_done));
        let end = crate::rows_io::now_ns() + 5_000_000_000;
        while other.read().0 == 0 {
            assert!(crate::rows_io::now_ns() < end, "OtherStreamTimedOut");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let b = Reply::new();
        let first_static: &'static [u32] = Box::leak(first.to_vec().into_boxed_slice());
        let req = Box::new(Request {
            prompt: first_static,
            max_tokens: 8,
            history_len: 704,
            ..Request::default()
        });
        host.submit(3, req, Box::new(b.clone())).expect("the queue");
        let _open = OpenGate;
        if mode != Mode::Off {
            wait_entered();
            let progress = Arc::new(AtomicBool::new(false));
            let n0 = other.arm(Some(Arc::clone(&progress)));
            wait_flag(&progress, "OtherProgressTimedOut");
            let _ = other.arm(None);
            assert!(other.read().0 > n0); // the other stream decodes while the read is under way
            assert_eq!(None, b.read().1); // and the returning request waits, not admitted
            if mode == Mode::Cancelled {
                tensorfold_engine::Engine::cancel(host.as_ref(), 3);
            }
            if mode == Mode::Cancelled {
                let _ = b.wait();
            }
            GATE_OPEN.store(true, Ordering::Release);
        }
        seen.reason = b.wait();
        let (n, cached, _, tokens) = b.read();
        seen.cached = cached;
        seen.n = n.min(seen.tokens.len());
        seen.tokens[..seen.n].copy_from_slice(&tokens[..seen.n]);
        slow_done.store(true, Ordering::Release);
        let other_reason = other.wait();
        assert_eq!(Reason::Stop, other_reason);
    }

    /// The fake's replies read the whole history: tokens a wrong restored row
    /// would change.
    fn fresh(first: &[u32], out: &mut [u32]) {
        let mut history = first.to_vec();
        for x in out.iter_mut() {
            *x = fake::next(&history, None, history.len() as u64);
            history.push(*x);
        }
    }

    fn run(mode: Mode, first: &mut [u32; 706]) -> Seen {
        let root = std::env::temp_dir().join(format!(
            "tf-host-fetch-{mode:?}-{}",
            std::process::id()
        ));
        let root = root.to_string_lossy().into_owned();
        let _ = std::fs::remove_dir_all(&root);
        let mut s = Seen::default();
        session(&root, None, first, &mut s);
        let mut s = Seen::default();
        session(&root, Some(mode), first, &mut s);
        let _ = std::fs::remove_dir_all(&root);
        s
    }

    /// Mirrors `lane_host_fetch_test.zig:251`.
    #[test]
    fn a_returning_conversations_state_is_read_ahead_while_another_decodes_its_reply_equals_off_and_fresh() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut first = [0u32; 706];
        let off = run(Mode::Off, &mut first);
        let mut want = [0u32; 8];
        fresh(&first, &mut want);
        let on = run(Mode::On, &mut first);
        for s in [&off, &on] {
            assert_eq!(Reason::Length, s.reason);
            assert_eq!(Some(600), s.cached);
            assert_eq!(&want[..], &s.tokens[..s.n]);
            assert_eq!(1, s.reads);
        }
        assert_eq!(0, off.counts.made); // TENSORFOLD_RESTORE_PREFETCH=0: read at admission, as before
        assert_eq!(1, on.counts.made);
        assert_eq!(1, on.counts.used);
        assert_eq!(1, on.counts.freed);
    }

    /// Mirrors `lane_host_fetch_test.zig:269`.
    #[test]
    fn a_returning_request_cancelled_while_its_read_is_under_way_ends_once_the_read_is_freed_once() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut first = [0u32; 706];
        let s = run(Mode::Cancelled, &mut first);
        assert_eq!(Reason::Cancelled, s.reason);
        assert_eq!(None, s.cached);
        assert_eq!(0, s.reads);
        assert_eq!(1, s.counts.made);
        assert_eq!(1, s.counts.freed);
        assert_eq!(1, s.counts.cancelled);
        assert_eq!(0, s.counts.used);
    }
}
