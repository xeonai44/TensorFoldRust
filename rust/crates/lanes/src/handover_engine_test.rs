//! Handover engine asks on a lane host: scope open/drop/export/import, the
//! bundle lifecycle and the scope-lost refusal.
//!
//! Adapted from upstream's handover walks (`lane_host_scope_test.zig`,
//! `lane_host_scope_read_test.zig`) to the port's slice: the scoped-request
//! lookup/keep flow in `lane_job`/`lane_stream` is not ported, so scope stores
//! are seeded directly here; the ask path, bundle format, error names, decoded
//! span keying and host stop/scope cleanup are the port's own.

#[cfg(test)]
mod tests {
    use std::cell::UnsafeCell;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    use crate::backend::FixedClock;
    use crate::cache_modes::Span;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use crate::prompt_cache::{CacheStore, Lookup, Rules, Saved, Snapshots, Store, StoreError};
    use crate::rows_ask::{Ask, Keys, Op, Queued};
    use crate::rows_store::{Error as RowsError, Options, RowsImage};
    use tensorfold_core::handover_bundle as bundle;
    use tensorfold_core::rows_image::{Part, Range};
    use tensorfold_engine::Info;

    const ID: &str = "00112233445566778899aabbccddeeff";
    const DIGEST: &str = "aabbccdd00112233445566778899abcdaabbccdd00112233445566778899abcd";

    struct SavedState {
        tokens: UnsafeCell<Vec<u32>>,
    }
    // Safety: one engine thread touches the saved tokens at a time (the rows
    // writer gathers on it, reads scatter on it).
    unsafe impl Send for SavedState {}

    #[derive(Clone)]
    struct Snaps {
        prompt: Arc<Mutex<Vec<u32>>>,
    }

    impl Snaps {
        fn new() -> Snaps {
            Snaps {
                prompt: Arc::new(Mutex::new(Vec::new())),
            }
        }
        fn set(&self, prompt: &[u32]) {
            *self.prompt.lock().unwrap() = prompt.to_vec();
        }
    }

    fn flat(tokens: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(tokens.len() * 4);
        for t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    impl Snapshots for Snaps {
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
            let src = flat(unsafe { &*s.tokens.get() });
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > src.len() || o + len > out.len() {
                    return Err(RowsError::RowsRead);
                }
                out[o..o + len].copy_from_slice(&src[off..off + len]);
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
            let mut bytes = flat(tokens);
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > bytes.len() || o + len > input.len() {
                    return Err(RowsError::RowsRead);
                }
                bytes[off..off + len].copy_from_slice(&input[o..o + len]);
                o += len;
            }
            *tokens = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
                .collect();
            Ok(())
        }
    }

    struct SharedStore(Arc<Mutex<Store<Snaps>>>);

    impl CacheStore for SharedStore {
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
        fn imprint_answer(&mut self, ask: &mut Ask, keys: Keys, decoded: bool) {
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

    struct Rig {
        host: Arc<LaneHost>,
        store: Arc<Mutex<Store<Snaps>>>,
        snaps: Snaps,
        root: std::path::PathBuf,
    }

    fn rig(tag: &str, budget: u64, with_disk: bool) -> Rig {
        let root = std::env::temp_dir().join(format!(
            "tf-handover-{tag}-{}",
            std::process::id()
        ));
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
        let snaps = Snaps::new();
        let mut store = Store::new(
            snaps.clone(),
            Rules {
                min_prompt: 0,
                min_gap: 1,
                ..Rules::default()
            },
            budget,
        );
        store.most = 16;
        if with_disk {
            let opts = Options {
                root: root.to_string_lossy().into_owned(),
                identity: 7,
                cap: 1 << 30,
                floor: 0,
                daily: 1 << 30,
                cadence: Some(crate::rows_cadence::Policy::default()),
                ..Options::default()
            };
            let rows = crate::rows_store::Rows::open(&mut store.family, opts)
                .expect("the rows store opens");
            store.disk = Some(rows);
        }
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
        Rig {
            host,
            store,
            snaps,
            root,
        }
    }

    impl Rig {
        fn finish(self) {
            self.host.stop();
            drop(self.host);
            self.store.lock().unwrap().clear();
            drop(self.store);
            let _ = std::fs::remove_dir_all(&self.root);
        }

        fn ask(&self, a: Ask) -> Queued {
            let q = Queued::new(a);
            assert!(self.host.imprint_ask(q.clone()), "ask refused");
            assert!(q.wait(5000), "ask timed out");
            q
        }

        fn open(&self, scope: u64) -> Option<String> {
            let mut a = Ask::new(Op::ScopeOpen);
            a.scope = scope;
            self.ask(a).lock().failed.clone()
        }

        fn drop_scope(&self, scope: u64, id_hex: &str) -> Option<String> {
            let mut a = Ask::new(Op::ScopeDrop);
            a.scope = scope;
            a.id_hex = id_hex.to_string();
            self.ask(a).lock().failed.clone()
        }

        fn export(
            &self,
            scope: u64,
            id: &str,
            prompt: &[u32],
            spans: &[Span],
        ) -> (Option<String>, u32, u64, Queued) {
            let mut a = Ask::new(Op::ExportState);
            a.scope = scope;
            a.id_hex = id.to_string();
            a.token_sha256 = DIGEST.to_string();
            a.model = "t".to_string();
            a.prompt = prompt.to_vec();
            a.spans = spans.to_vec();
            a.now_ms = 1;
            a.expires_ms = 1000;
            let q = self.ask(a);
            let g = q.lock();
            (g.failed.clone(), g.at, g.identity, q.clone())
        }

        fn import(
            &self,
            scope: u64,
            id: &str,
            prompt: &[u32],
            spans: &[Span],
        ) -> (Option<String>, u32, bool, bool, Queued) {
            let mut a = Ask::new(Op::ImportState);
            a.scope = scope;
            a.id_hex = id.to_string();
            a.token_sha256 = DIGEST.to_string();
            a.prompt = prompt.to_vec();
            a.spans = spans.to_vec();
            a.now_ms = 5;
            let q = self.ask(a);
            let g = q.lock();
            (
                g.failed.clone(),
                g.at,
                g.proven,
                g.detail.iter().all(|&b| b == 0),
                q.clone(),
            )
        }

        fn keep(&self, scope: u64, prompt: &[u32], at: u32, spans: &[Span]) {
            self.snaps.set(prompt);
            let mut g = self.store.lock().unwrap();
            let idx = g.scoped.find_index(scope).expect("scope is open");
            let slot = &mut g.scoped.slots[idx];
            assert!(slot.store.keep_born(
                prompt,
                prompt.len() as u32,
                at,
                std::ptr::null_mut(),
                &[],
                spans,
            ));
        }
    }

    fn prompt8() -> Vec<u32> {
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    }

    /// Mirrors the export/import half of upstream
    /// `lane_host_scope_test.zig:109`: a scope's longest state round-trips
    /// through a bundle, import keys the host's spans (none when decoded rows
    /// are off), a re-import is refused, scope drop removes the bundle and a
    /// stop frees every scope store.
    #[test]
    fn handover_engine_round_trips_a_scope_bundle_and_stop_frees_scope_stores() {
        let r = rig("roundtrip", 1 << 20, true);
        assert_eq!(None, r.open(7));
        assert_eq!(1, r.store.lock().unwrap().scope_count());
        let prompt = prompt8();
        // Host keeps no decoded reply rows, so the state has no spans.
        r.keep(7, &prompt, 6, &[]);
        // An ask that names spans still finds it: spans are keyed only when
        // decoded_rows is on.
        let (failed, at, identity, out) = r.export(7, ID, &prompt, &[[3, 5]]);
        assert_eq!(None, failed);
        assert_eq!(6, at);
        assert_eq!(7, identity);
        assert!(out.lock().done.load(Ordering::Acquire));
        let bundle_root = r.root.join("handovers");
        assert!(bundle_root.join(ID).is_dir());
        // import creates the scope store itself
        let (failed, at, proven, clean, inp) = r.import(8, ID, &prompt, &[[3, 5]]);
        assert_eq!(None, failed);
        assert_eq!(6, at);
        assert!(proven && clean);
        assert!(inp.lock().done.load(Ordering::Acquire));
        assert_eq!(2, r.store.lock().unwrap().scope_count());
        assert!(r.store.lock().unwrap().scoped.find(8).is_some());
        assert!(!bundle_root.join(ID).exists()); // claimed and removed once live
        // the scope's state is present for a later request
        let scoped = r.store.lock().unwrap();
        let slot8 = scoped.scoped.find(8).unwrap();
        assert_eq!(1, slot8.store.entries().len());
        assert_eq!(6, slot8.store.entries()[0].at);
        assert!(slot8.imported && !slot8.lost);
        drop(scoped);
        // a second import of the same (now consumed) id is refused, not lost
        let (failed, ..) = r.import(8, ID, &prompt, &[]);
        assert_eq!(Some("HandoverNotFound".to_string()), failed);
        assert!(!r.store.lock().unwrap().scoped.find(8).unwrap().lost);
        // scope drop removes the bundle this engine wrote and claimed leftovers
        let id2 = "ffeeddccbbaa99887766554433221100";
        let (failed, ..) = r.export(7, id2, &prompt, &[]);
        assert_eq!(None, failed);
        assert!(bundle_root.join(id2).is_dir());
        let leftover = bundle_root.join(format!(".{id2}.used-0123456789abcdef"));
        std::fs::create_dir_all(&leftover).unwrap();
        assert_eq!(None, r.drop_scope(7, id2));
        assert!(!bundle_root.join(id2).exists());
        assert!(!leftover.exists());
        assert!(r.store.lock().unwrap().scoped.find(7).is_none());
        // stop runs the scope cleanup: every carved budget and state returns
        r.finish();
    }

    /// Mirrors the cleanup accounting of `lane_host_scope_test.zig:109`: a stop
    /// frees the remaining scope stores and gives bytes/states back to the
    /// shared store.
    #[test]
    fn handover_engine_stop_returns_scope_budget_and_states_to_the_shared_store() {
        let r = rig("stopclean", 1 << 20, true);
        assert_eq!(None, r.open(7));
        let prompt = prompt8();
        r.keep(7, &prompt, 6, &[]);
        {
            let g = r.store.lock().unwrap();
            assert_eq!((1 << 20) - (1 << 20) / 8, g.budget); // scope open carved a share
            assert_eq!(16 - crate::handover_stores::STATES_EACH, g.most);
        }
        r.host.stop();
        {
            let mut g = r.store.lock().unwrap();
            assert_eq!(1 << 20, g.budget);
            assert_eq!(16, g.most);
            assert_eq!(0, g.scope_count());
            g.clear();
            g.scopes_deinit();
        }
        drop(r.host);
        drop(r.store);
        let _ = std::fs::remove_dir_all(&r.root);
    }

    /// Mirrors the decoded-reply keying walk (`lane_host_scope_test.zig:425`):
    /// when decoded rows are on, export and import key the ask's spans; a
    /// mismatched import leaves an existing scope lost.
    #[test]
    fn handover_engine_keys_decoded_spans_when_the_host_keeps_reply_rows() {
        let r = rig("spans", 1 << 20, true);
        r.host.set_decoded_rows(true);
        assert_eq!(None, r.open(7));
        let prompt = prompt8();
        r.keep(7, &prompt, 6, &[[3, 5]]);
        // wrong spans do not find the state
        let (failed, ..) = r.export(7, ID, &prompt, &[]);
        assert_eq!(Some("HandoverNoState".to_string()), failed);
        let (failed, at, ..) = r.export(7, ID, &prompt, &[[3, 5]]);
        assert_eq!(None, failed);
        assert_eq!(6, at);
        let id2 = "ffeeddccbbaa99887766554433221100";
        let (failed, ..) = r.export(7, id2, &prompt, &[[3, 5]]);
        assert_eq!(None, failed);
        // matching spans import into a fresh scope
        let (failed, at, proven, ..) = r.import(8, ID, &prompt, &[[3, 5]]);
        assert_eq!(None, failed);
        assert_eq!(6, at);
        assert!(proven);
        // wrong spans are a prompt difference: an existing scope is lost, an
        // absent one is not left behind
        assert_eq!(None, r.open(9));
        let (failed, at, proven, clean, _) = r.import(9, id2, &prompt, &[[3, 4]]);
        assert_eq!(Some("HandoverPromptDiffers".to_string()), failed);
        assert_eq!(0, at);
        assert!(proven && clean);
        let g = r.store.lock().unwrap();
        assert!(g.scoped.find(9).unwrap().lost);
        assert_eq!(3, g.scope_count()); // 7, 8 and the lost 9 remain
        drop(g);
        r.finish();
    }

    /// Mirrors the refusal walks (`lane_host_scope_test.zig`, `rows_ask`'s
    /// handover cases): scope errors, missing disk, unknown scope, missing
    /// bundle, and a corrupt bundle marking a scope lost while its shorter RAM
    /// state stays.
    #[test]
    fn handover_engine_refuses_bad_scopes_and_marks_a_scope_lost_on_a_corrupt_bundle() {
        let r = rig("refusals", 1 << 20, true);
        assert_eq!(Some("HandoverScope".to_string()), r.open(0));
        for s in 1..=crate::handover_stores::MAX_SCOPES as u64 {
            assert_eq!(None, r.open(s));
        }
        assert_eq!(
            Some("HandoverScopes".to_string()),
            r.open(crate::handover_stores::MAX_SCOPES as u64 + 1)
        );
        assert_eq!(None, r.drop_scope(1, ""));
        assert_eq!(None, r.open(crate::handover_stores::MAX_SCOPES as u64 + 1));
        // scope with no state
        let prompt = prompt8();
        let (failed, ..) = r.export(2, ID, &prompt, &[]);
        assert_eq!(Some("HandoverNoState".to_string()), failed);
        // unknown bundle
        let (failed, at, proven, ..) = r.import(3, ID, &prompt, &[]);
        assert_eq!(Some("HandoverNotFound".to_string()), failed);
        assert_eq!(0, at);
        assert!(!proven); // not found before the token matched: id kept
        assert!(!r.store.lock().unwrap().scoped.find(3).unwrap().lost);
        // a corrupt bundle (one payload byte flipped) passes the file check
        // enough to be proven, fails its copy, and marks the prior scope lost;
        // the shorter RAM state remains
        let short = vec![1u32, 2, 3, 4];
        r.keep(3, &short, 4, &[]);
        assert_eq!(1, r.store.lock().unwrap().scoped.find(3).unwrap().store.entries().len());
        let handovers = r.root.join("handovers");
        let src = r.root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("s1.st"), b"state metadata").unwrap();
        std::fs::write(src.join("b1.blk"), b"rows of block one").unwrap();
        bundle::write(
            &handovers,
            bundle::Source {
                dir: &src,
                names: &["s1.st", "b1.blk"],
            },
            &bundle::Manifest {
                format: bundle::FORMAT,
                id: ID.to_string(),
                token_sha256: DIGEST.to_string(),
                identity: 7,
                store: "0123abcd".to_string(),
                model: "t".to_string(),
                tokens: 4,
                created_ms: 1,
                expires_ms: 1000,
                files: Vec::new(),
            },
        )
        .unwrap();
        std::fs::write(
            handovers.join(ID).join("0123abcd").join("b1.blk"),
            b"rows of block onE",
        )
        .unwrap();
        let (failed, at, proven, clean, _) = r.import(3, ID, &prompt, &[]);
        assert_eq!(Some("HandoverCorrupt".to_string()), failed);
        assert_eq!(0, at);
        assert!(proven);
        assert!(!clean); // the corrupt file is named in detail
        {
            let g = r.store.lock().unwrap();
            let slot = g.scoped.find(3).unwrap();
            assert!(slot.lost);
            assert_eq!(1, slot.store.entries().len()); // shorter RAM remains
        }
        r.finish();
    }

    /// Handover asks on a host without a rows disk answer HandoverNoDisk; with
    /// a prior scope the failure does not fabricate a scope.
    #[test]
    fn handover_engine_answers_no_disk_without_a_store_disk() {
        let r = rig("nodisk", 1 << 20, false);
        let prompt = prompt8();
        let (failed, ..) = r.export(7, ID, &prompt, &[]);
        assert_eq!(Some("HandoverNoDisk".to_string()), failed);
        let (failed, ..) = r.import(7, ID, &prompt, &[]);
        assert_eq!(Some("HandoverNoDisk".to_string()), failed);
        assert_eq!(None, r.open(7));
        let (failed, ..) = r.export(7, ID, &prompt, &[]);
        assert_eq!(Some("HandoverNoDisk".to_string()), failed);
        r.finish();
    }

    /// A failed first import frees the scope store it opened (upstream
    /// `handover_engine.zig:109` errdefer): NoRoom after opening leaves no
    /// scope and returns the carved budget.
    #[test]
    fn handover_engine_failed_first_import_frees_the_opened_scope_store() {
        // a large shared store exports a valid bundle under the shared root
        {
            let r = rig("import-room", 1 << 20, true);
            assert_eq!(None, r.open(7));
            let prompt = prompt8();
            r.keep(7, &prompt, 6, &[]);
            let (failed, ..) = r.export(7, ID, &prompt, &[]);
            assert_eq!(None, failed);
            r.host.stop();
            drop(r.host);
            r.store.lock().unwrap().clear();
            drop(r.store);
        }
        let root = std::env::temp_dir().join(format!(
            "tf-handover-import-room-{}",
            std::process::id()
        ));
        // the same root, a small shared store: a scope gets 512/8 = 64 bytes,
        // less than the 6-token state's 88 bytes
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
        let snaps = Snaps::new();
        let mut store = Store::new(
            snaps,
            Rules {
                min_prompt: 0,
                min_gap: 1,
                ..Rules::default()
            },
            512,
        );
        store.most = 16;
        let opts = Options {
            root: root.to_string_lossy().into_owned(),
            identity: 7,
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
                lanes: 1,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore(Arc::clone(&store))))
        .start();
        let mut a = Ask::new(Op::ImportState);
        a.scope = 8;
        a.id_hex = ID.to_string();
        a.token_sha256 = DIGEST.to_string();
        a.prompt = prompt8();
        a.now_ms = 5;
        let q = Queued::new(a);
        assert!(host.imprint_ask(q.clone()));
        assert!(q.wait(5000));
        assert_eq!(Some("HandoverNoRoom".to_string()), q.lock().failed.clone());
        {
            let g = store.lock().unwrap();
            assert_eq!(0, g.scope_count());
            assert_eq!(512, g.budget);
            assert_eq!(16, g.most);
            assert!(g.scoped.slots.is_empty());
        }
        host.stop();
        drop(host);
        store.lock().unwrap().clear();
        drop(store);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Port-added: asking a handover op on a store without scope support still
    /// answers HandoverUnsupported through the trait default, and no event is
    /// fabricated.
    #[test]
    fn handover_engine_default_cache_seam_answers_unsupported() {
        struct NoScopes;
        impl CacheStore for NoScopes {
            fn lookup_rewind(
                &mut self,
                _prompt: &[u32],
                _history_len: u32,
                _rewind_len: u32,
                _shared: &[u32],
                _starts: &[u32],
            ) -> Lookup {
                Lookup::default()
            }
            fn keep(
                &mut self,
                _prompt: &[u32],
                _at: u32,
                _owner: *mut core::ffi::c_void,
                _starts: &[u32],
            ) -> bool {
                false
            }
            fn resumed(&mut self, _id: u64, _prompt: &[u32], _ok: bool) {}
            fn saved_ptr(&mut self, _id: u64) -> *mut core::ffi::c_void {
                std::ptr::null_mut()
            }
            fn entry_at(&self, _id: u64) -> u32 {
                0
            }
            fn clear(&mut self) {}
            fn counts_kept(&self) -> u64 {
                0
            }
        }
        let mut cache = NoScopes;
        let mut q = Ask::new(Op::ImportState);
        CacheStore::imprint_answer(&mut cache, &mut q, Keys::default(), false);
        assert!(q.done.load(Ordering::Acquire));
        assert_eq!(Some("HandoverUnsupported"), q.failed.as_deref());
    }
}
