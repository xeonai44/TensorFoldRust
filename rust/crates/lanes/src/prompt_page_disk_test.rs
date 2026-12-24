//! Real radix store, real page pool, real background files, and an exact
//! deterministic recurrence oracle.
//!
//! Port of `zig/src/core/prompt_page_disk_test.zig` (491 lines) over the
//! ported `Tier`, `RadixTree` and `session_store::Store`. Walks that need the
//! lane host queue or the full family attach are marked skipped and sit at the
//! end of the file.

#[cfg(test)]
pub(crate) mod tests {
    use super::super::lane_host::LaneHost;
    use super::super::lane_host_fetch::PageDiskQueue;
    use super::super::page_disk_files as fs;
    use super::super::prompt_cache::{Saved, Snapshots, StoreError};
    use super::super::prompt_page_disk::{Codec, Error, Identity, Tier};
    use super::super::prompt_radix_make::Decl;
    use super::super::prompt_radix_tree::RadixTree;
    use super::super::rows_io as clock;
    use std::cell::RefCell;
    use std::rc::Rc;
    use tensorfold_core::kv_pool;
    use tensorfold_core::prompt_radix::{Query, SharedPool};
    use tensorfold_core::prompt_rules::Rules;
    use tensorfold_core::rows_chain::Name;
    use tensorfold_core::session_pool::{Family, Layout, Pool as SessionPool};
    use tensorfold_core::session_store::{pages_at, Limits, Policy, Store};
    use tensorfold_engine::Request;

    const FAMS: [Family<'static>; 0] = [];

    /// Upstream `State` (`prompt_page_disk_test.zig:8`): 16 bytes.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct State {
        pub(crate) at: u32,
        pub(crate) reserved: u32,
        pub(crate) hash: u64,
    }

    const STATE_BYTES: usize = 16;

    fn state_bytes(s: State) -> [u8; STATE_BYTES] {
        let mut out = [0u8; STATE_BYTES];
        out[..4].copy_from_slice(&s.at.to_le_bytes());
        out[4..8].copy_from_slice(&s.reserved.to_le_bytes());
        out[8..16].copy_from_slice(&s.hash.to_le_bytes());
        out
    }

    fn state_from_bytes(b: &[u8]) -> State {
        State {
            at: u32::from_le_bytes(b[..4].try_into().expect("4 bytes")),
            reserved: u32::from_le_bytes(b[4..8].try_into().expect("4 bytes")),
            hash: u64::from_le_bytes(b[8..16].try_into().expect("8 bytes")),
        }
    }

    pub(crate) struct Fake {
        data: [[u8; 16]; 64],
        pub(crate) live: State,
        pub(crate) imports: usize,
        pub(crate) fail_page: Option<usize>,
        pub(crate) fail_state: bool,
        pub(crate) blanks: usize,
        pub(crate) drops: usize,
    }

    impl Default for Fake {
        fn default() -> Fake {
            Fake {
                data: [[0u8; 16]; 64],
                live: State::default(),
                imports: 0,
                fail_page: None,
                fail_state: false,
                blanks: 0,
                drops: 0,
            }
        }
    }

    #[derive(Clone)]
    struct FakeRef(Rc<RefCell<Fake>>);

    impl Snapshots for FakeRef {
        fn bytes(&self, _at: u32) -> u64 {
            STATE_BYTES as u64
        }

        fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
            let mut s = self.0.borrow().live;
            s.at = at;
            let b: Saved = Box::new(s);
            Ok(b)
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            saved: &Saved,
        ) -> Result<(), StoreError> {
            let s = *saved.downcast_ref::<State>().ok_or(StoreError::CopyFailed)?;
            self.0.borrow_mut().live = s;
            Ok(())
        }

        fn drop_saved(&mut self, _saved: Saved) {
            self.0.borrow_mut().drops += 1;
        }

        fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
            saved
                .downcast_ref::<State>()
                .map_or(std::ptr::null_mut(), |s| s as *const State as *mut core::ffi::c_void)
        }
    }

    impl Codec for FakeRef {
        fn page_bytes(&self) -> u64 {
            16
        }

        fn read_page(&mut self, id: u32, out: &mut [u8]) -> Result<(), Error> {
            let f = self.0.borrow();
            out.copy_from_slice(&f.data[id as usize]);
            Ok(())
        }

        fn write_page(&mut self, id: u32, input: &[u8]) -> Result<(), Error> {
            let mut f = self.0.borrow_mut();
            if f.fail_page == Some(f.imports) {
                return Err(Error::Codec("InjectedCodec".to_string()));
            }
            f.data[id as usize].copy_from_slice(input);
            f.imports += 1;
            Ok(())
        }

        fn has_state(&self) -> bool {
            true
        }

        fn state_size(&mut self, saved: &Saved) -> Result<u64, Error> {
            saved
                .downcast_ref::<State>()
                .map(|_| STATE_BYTES as u64)
                .ok_or(Error::Corrupt)
        }

        fn read_state(
            &mut self,
            saved: &Saved,
            off: u64,
            out: &mut [u8],
        ) -> Option<Result<(), Error>> {
            let s = *saved.downcast_ref::<State>()?;
            let bytes = state_bytes(s);
            let off = off as usize;
            if off + out.len() > bytes.len() {
                return Some(Err(Error::Corrupt));
            }
            out.copy_from_slice(&bytes[off..off + out.len()]);
            Some(Ok(()))
        }

        fn state_blank(&mut self, at: u32, len: u64) -> Option<Result<Saved, Error>> {
            if len != STATE_BYTES as u64 {
                return Some(Err(Error::Corrupt));
            }
            self.0.borrow_mut().blanks += 1;
            let s: Saved = Box::new(State { at, ..State::default() });
            Some(Ok(s))
        }

        fn write_state(
            &mut self,
            saved: &mut Saved,
            off: u64,
            input: &[u8],
        ) -> Option<Result<(), Error>> {
            let s = saved.downcast_mut::<State>()?;
            if self.0.borrow().fail_state {
                return Some(Err(Error::Codec("InjectedCodec".to_string())));
            }
            let mut bytes = state_bytes(*s);
            let off = off as usize;
            if off + input.len() > bytes.len() {
                return Some(Err(Error::Corrupt));
            }
            bytes[off..off + input.len()].copy_from_slice(input);
            *s = state_from_bytes(&bytes);
            Some(Ok(()))
        }

        fn state_finish(&mut self, saved: &mut Saved) -> Option<Result<(), Error>> {
            let s = saved.downcast_ref::<State>()?;
            if s.reserved != 0 {
                return Some(Err(Error::Corrupt));
            }
            Some(Ok(()))
        }
    }

    /// Upstream `Rig` (`prompt_page_disk_test.zig:77`).
    pub(crate) struct Rig {
        pub(crate) fake: Rc<RefCell<Fake>>,
        kv: Rc<RefCell<kv_pool::Pool>>,
        pub(crate) s: Store<'static>,
        pub(crate) tier: Tier,
    }

    pub(crate) fn identity_base() -> Identity {
        Identity { checkpoint: [1u8; 32], profile: [2u8; 32] }
    }

    fn limits(cap: u64, daily: u64, staging: u64, reads: u64) -> fs::Limits {
        fs::Limits { cap, daily, floor: 0, staging, reads }
    }

    impl Rig {
        pub(crate) fn open(root: &str, id: Identity) -> Result<Rig, Error> {
            Self::open_with(root, id, limits(1 << 26, 1 << 27, 1 << 20, 1 << 20))
        }

        fn open_with(root: &str, id: Identity, lim: fs::Limits) -> Result<Rig, Error> {
            let fake = Rc::new(RefCell::new(Fake::default()));
            let kv = Rc::new(RefCell::new(kv_pool::Pool::init(64, 16)));
            let pool = SessionPool::init(Layout { families: &FAMS, page: 4 }, 64 * 4, 1, 0)
                .expect("session pool");
            let mut s = Store::new(pool, Policy::default());
            s.rules = Rules { page: 4, grid: 4, planned: true, min_gap: 0, ..Rules::default() };
            let tree = RadixTree::new(
                Box::new(FakeRef(fake.clone())),
                Decl::default(),
                4,
                0,
                1,
                true,
            );
            s = s.with_radix(Box::new(tree));
            s = s.with_radix_pages(Box::new(SharedPool::new(kv.clone())));
            s.limit(Limits { pages: 64, snaps: 2 });
            let codec = Box::new(FakeRef(fake.clone()));
            let tier = Tier::open(&mut s, root, id, codec, lim)?;
            Ok(Rig { fake, kv, s, tier })
        }

        pub(crate) fn close(mut self) {
            self.s.deinit();
        }

        pub(crate) fn keep(&mut self, q: &Query<'_>, at: u32) {
            let n = (at / 4) as usize;
            let mut ids = vec![0u32; n];
            assert!(self.kv.borrow_mut().hold(&mut ids));
            {
                let mut f = self.fake.borrow_mut();
                for (i, id) in ids.iter().enumerate() {
                    let words = &q.key[i * 4..][..4];
                    let mut bytes = [0u8; 16];
                    for (w, chunk) in words.iter().zip(bytes.chunks_exact_mut(4)) {
                        chunk.copy_from_slice(&w.to_le_bytes());
                    }
                    f.data[*id as usize] = bytes;
                }
                f.live = State { at, hash: hash(&q.key[..at as usize]), reserved: 0 };
            }
            let mut path = vec![0u32; n];
            let kept = self.s.keep(q, at, std::ptr::null_mut(), &ids, &mut path);
            for id in &ids {
                self.kv.borrow_mut().release(*id);
            }
            assert!(kept.held);
        }

        pub(crate) fn flush(&mut self) -> Result<(), Error> {
            let until = clock::now_ns() + 5 * 1_000_000_000;
            loop {
                self.tier.flush(&mut self.s);
                if self.tier.pending_len() == 0 && self.tier.worker().idle() {
                    self.tier.flush(&mut self.s);
                    break;
                }
                if clock::now_ns() > until {
                    return Err(Error::DiskTimeout);
                }
                clock::nap();
            }
            Ok(())
        }

        pub(crate) fn evict(&mut self, q: &Query<'_>) -> Result<(), Error> {
            let f = self.s.find_prompt(q).ok_or(Error::Corrupt)?;
            let Store { tree, radix_pages, pool, .. } = &mut self.s;
            let mut at = pages_at(radix_pages, pool);
            tree.as_mut().unwrap().evict_at_state(f, at.get());
            Ok(())
        }

        pub(crate) fn begin(&mut self, q: &Query<'_>) -> Result<u32, Error> {
            let mut adopt: Vec<u32> = Vec::new();
            let p = self
                .s
                .begin(q, 0, &[], std::ptr::null_mut(), &mut adopt)
                .map_err(|_| Error::Corrupt)?;
            {
                let f = self.fake.borrow();
                for (i, id) in adopt.iter().enumerate() {
                    let words = &q.key[i * 4..][..4];
                    let mut bytes = [0u8; 16];
                    for (w, chunk) in words.iter().zip(bytes.chunks_exact_mut(4)) {
                        chunk.copy_from_slice(&w.to_le_bytes());
                    }
                    assert_eq!(&f.data[*id as usize], &bytes);
                }
            }
            for id in &adopt {
                self.kv.borrow_mut().release(*id);
            }
            Ok(p.from)
        }

        pub(crate) fn pool_available(&self) -> usize {
            self.kv.borrow().available()
        }
    }

    fn hash(tokens: &[u32]) -> u64 {
        let mut h: u64 = 0;
        for &v in tokens {
            h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
        }
        h
    }

    const PROMPT_A: [u32; 17] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

    pub(crate) fn tmp_root(tag: &str) -> String {
        let root = std::env::temp_dir().join(format!(
            "tf-prompt-page-disk-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root.to_string_lossy().into_owned()
    }

    /// Mirrors `prompt_page_disk_test.zig:144`: eviction restores exact page
    /// and recurrence bytes on the actual radix begin path.
    #[test]
    fn eviction_restores_exact_page_and_recurrence_bytes_on_the_actual_radix_begin_path() {
        let root = tmp_root("evict");
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let prompt = PROMPT_A;
        let q = Query::of(&prompt);
        r.keep(&q, 16);
        r.flush().unwrap();
        r.evict(&q).unwrap();
        assert_eq!(r.pool_available(), 64);
        r.fake.borrow_mut().live = State::default();
        assert_eq!(r.begin(&q).unwrap(), 16);
        assert_eq!(r.fake.borrow().live.hash, hash(&prompt[..16]));
        assert_eq!(r.tier.counts().restored, 1);
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    const PROMPT_STARTS: [u32; 4] = [4, 8, 12, 16];

    /// Mirrors `prompt_page_disk_test.zig:164`: full checkpoint/profile
    /// digests, exact optional salt, namespace and cut schedule isolate
    /// identical keys.
    #[test]
    fn full_checkpoint_profile_digests_exact_optional_salt_namespace_and_cut_schedule_isolate_identical_keys() {
        let root = tmp_root("digests");
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let mut q = Query::of(&PROMPT_A);
        r.keep(&q, 16);
        r.flush().unwrap();
        r.evict(&q).unwrap();
        for case in 0..5 {
            match case {
                0 => r.tier.set_identity(Identity {
                    checkpoint: {
                        let mut c = identity_base().checkpoint;
                        c[31] ^= 1;
                        c
                    },
                    profile: identity_base().profile,
                }),
                1 => r.tier.set_identity(Identity {
                    checkpoint: identity_base().checkpoint,
                    profile: {
                        let mut p = identity_base().profile;
                        p[31] ^= 1;
                        p
                    },
                }),
                2 => q.salt = Some(0),
                3 => q.namespace = 8,
                4 => q.starts = &PROMPT_STARTS,
                _ => unreachable!(),
            }
            assert_eq!(r.begin(&q).unwrap(), 0);
            assert_eq!(r.fake.borrow().imports, 0);
            r.tier.set_identity(identity_base());
            q = Query::of(&PROMPT_A);
        }
        // The same masked token words still need the complete tenant salt,
        // including a high-bit change.
        q.salt = Some(7);
        r.keep(&q, 16);
        r.flush().unwrap();
        r.evict(&q).unwrap();
        q.salt = Some(7 ^ (1u64 << 63));
        assert_eq!(r.begin(&q).unwrap(), 0);
        q.salt = Some(7);
        assert_eq!(r.begin(&q).unwrap(), 16);
        assert_eq!(r.fake.borrow().live.hash, hash(&PROMPT_A[..16]));
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[derive(Clone, Copy)]
    enum Fault {
        Truncate,
        Payload,
        Footer,
        Torn,
    }

    /// Mirrors `prompt_page_disk_test.zig:201 plant`.
    fn plant(r: &Rig, fault: Fault) {
        let dir = r.tier.worker().dir().to_string();
        let ents = std::fs::read_dir(&dir).expect("worker dir");
        for ent in ents {
            let ent = ent.expect("entry");
            let name = ent.file_name();
            let Some(name) = name.to_str() else { continue };
            if !name.ends_with(".pblk") {
                continue;
            }
            let path = format!("{dir}/{name}");
            match fault {
                Fault::Truncate => {
                    let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                    f.set_len(7).unwrap();
                }
                Fault::Torn => {
                    std::fs::rename(&path, format!("{path}.part")).unwrap();
                }
                Fault::Payload | Fault::Footer => {
                    let mut bytes = std::fs::read(&path).unwrap();
                    let off = if matches!(fault, Fault::Footer) {
                        bytes.len() - 48
                    } else {
                        0
                    };
                    bytes[off] ^= 0x80;
                    std::fs::write(&path, &bytes).unwrap();
                }
            }
            return;
        }
        panic!("fixture file missing");
    }

    /// Mirrors `prompt_page_disk_test.zig:232`: truncated, torn, corrupted
    /// payload and wrong-key files recompute before any page is published.
    #[test]
    fn truncated_torn_corrupted_payload_and_wrong_key_files_recompute_before_any_page_is_published() {
        for (i, fault) in [Fault::Truncate, Fault::Torn, Fault::Payload, Fault::Footer]
            .into_iter()
            .enumerate()
        {
            let root = tmp_root(&format!("fault-{i}"));
            let mut r = Rig::open(&root, identity_base()).unwrap();
            let q = Query::of(&PROMPT_A);
            r.keep(&q, 16);
            r.flush().unwrap();
            r.evict(&q).unwrap();
            plant(&r, fault);
            assert_eq!(r.begin(&q).unwrap(), 0);
            assert_eq!(r.fake.borrow().imports, 0);
            assert_eq!(r.pool_available(), 64);
            assert_eq!(r.tier.counts().restored, 0);
            let misses = r.tier.counts();
            assert!(misses.no_page + misses.corrupt + misses.key_mismatch > 0);
            // A miss recomputes and repairs the rejected page on the writer.
            r.keep(&q, 16);
            r.flush().unwrap();
            r.evict(&q).unwrap();
            assert_eq!(r.begin(&q).unwrap(), 16);
            r.close();
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// Mirrors `prompt_page_disk_test.zig:258`: writes run on a different
    /// thread and pending immutable cuts pin their pages until staging.
    #[test]
    fn writes_run_on_a_different_thread_and_pending_immutable_cuts_pin_their_pages_until_staging() {
        let root = tmp_root("thread");
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let q = Query::of(&PROMPT_A);
        r.keep(&q, 16);
        let found = r.s.find_prompt(&q).unwrap();
        {
            let tree = r.s.tree.as_ref().unwrap();
            let rt = tree.as_any().downcast_ref::<RadixTree>().unwrap();
            assert_eq!(rt.tree.nodes[found.node as usize].pins, 1);
        }
        assert_eq!(r.tier.worker().writes(), 0);
        r.flush().unwrap();
        {
            let tree = r.s.tree.as_ref().unwrap();
            let rt = tree.as_any().downcast_ref::<RadixTree>().unwrap();
            assert_eq!(rt.tree.nodes[found.node as usize].pins, 0);
        }
        let worker = r.tier.worker();
        assert_ne!(worker.io_thread(), Some(std::thread::current().id()));
        assert!(worker.writes() >= 6);
        r.evict(&q).unwrap();
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `prompt_page_disk_test.zig:280`: queued read completes before
    /// lookup, cancellation frees its credit, and a later identical request
    /// can read.
    #[test]
    fn queued_read_completes_before_lookup_cancellation_frees_its_credit_and_a_later_identical_request_can_read() {
        let root = tmp_root("queue");
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let q = Query::of(&PROMPT_A);
        r.keep(&q, 16);
        r.flush().unwrap();
        r.evict(&q).unwrap();
        r.tier.prefetch(&mut r.s, &q);
        let unnamed = |_: [u8; 32]| false;
        r.tier.sweep(&unnamed);
        let until = clock::now_ns() + 1_000_000_000;
        while !r.tier.worker().idle() && clock::now_ns() < until {
            clock::nap();
        }
        r.tier.sweep(&unnamed);
        let request = r.tier.request_name(&r.s, &q);
        assert!(r.tier.worker().read_job(request).is_none());
        assert_eq!(r.tier.worker().read_used(), 0);
        r.tier.prefetch(&mut r.s, &q);
        while !r.tier.worker().idle() && clock::now_ns() < until {
            clock::nap();
        }
        let job = r.tier.worker().read_job(request).expect("read job");
        assert!(job.is_done());
        assert_eq!(r.fake.borrow().imports, 0); // Prefetch is file-only; it never calls the page codec.
        assert_eq!(r.begin(&q).unwrap(), 16);
        r.evict(&q).unwrap();
        assert_eq!(r.begin(&q).unwrap(), 16);
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `prompt_page_disk_test.zig:308`: cap, daily cap and read
    /// credits refuse work and remain fresh-pass exact.
    #[test]
    fn cap_daily_cap_and_read_credits_refuse_work_and_remain_fresh_pass_exact() {
        for case in 0..3 {
            let root = tmp_root(&format!("cap-{case}"));
            let lim = match case {
                0 => limits(0, 1 << 27, 1 << 20, 1 << 20),
                1 => limits(1 << 26, 0, 1 << 20, 1 << 20),
                _ => limits(1 << 26, 1 << 27, 1 << 20, 0),
            };
            let mut r = Rig::open_with(&root, identity_base(), lim).unwrap();
            let q = Query::of(&PROMPT_A);
            r.keep(&q, 16);
            r.flush().unwrap();
            r.evict(&q).unwrap();
            assert_eq!(r.begin(&q).unwrap(), 0);
            assert!(r.tier.counts().budget > 0);
            assert_eq!(r.fake.borrow().imports, 0);
            assert_eq!(r.pool_available(), 64);
            r.close();
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// Mirrors `prompt_page_disk_test.zig:330 advance`.
    fn advance(h_: u64, tokens: &[u32]) -> u64 {
        let mut h = h_;
        for &v in tokens {
            h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Mirrors `prompt_page_disk_test.zig:335 reply`.
    fn reply(h_: u64) -> [u32; 8] {
        let mut h = h_;
        let mut out = [0u32; 8];
        for v in &mut out {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (h >> 17) as u32;
        }
        out
    }

    /// Mirrors `prompt_page_disk_test.zig:344`: seeded multi-turn replay
    /// raises reused rows while exact reply tokens equal cache-off.
    #[test]
    fn seeded_multi_turn_replay_raises_reused_rows_while_exact_reply_tokens_equal_cache_off() {
        let root = tmp_root("replay");
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let mut prompt = [0u32; 129];
        let mut seed: u64 = 0x57219;
        for v in &mut prompt {
            seed = seed
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            *v = (seed >> 19) as u32;
        }
        let mut reused: usize = 0;
        let mut total: usize = 0;
        for turn in 0..16usize {
            let tokens = &prompt[..9 + turn * 8];
            let q = Query::of(tokens);
            r.fake.borrow_mut().live = State::default();
            let from = r.begin(&q).unwrap();
            total += tokens.len();
            reused += from as usize;
            let resumed = advance(r.fake.borrow().live.hash, &tokens[from as usize..]);
            assert_eq!(reply(hash(tokens)), reply(resumed));
            let at = ((tokens.len() - 1) / 4 * 4) as u32;
            r.keep(&q, at);
            r.flush().unwrap();
            r.evict(&q).unwrap(); // More pressure than the retained VRAM budget: each turn loses every saved cut.
        }
        assert!(reused > total / 2);
        assert_eq!(r.tier.counts().restored, 15);
        println!(
            "page disk replay: turns=16 reused={reused}/{total}; cache-off reused=0; exact synthetic replies=16"
        );
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `prompt_page_disk_test.zig:378`: request memory pressure
    /// abandons pinned staging without any filesystem or device copy.
    #[test]
    fn request_memory_pressure_abandons_pinned_staging_without_any_filesystem_or_device_copy() {
        let root = tmp_root("pressure");
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let q = Query::of(&PROMPT_A);
        r.keep(&q, 16);
        assert!(r.s.reclaim(64));
        assert_eq!(r.tier.pending_len(), 0);
        assert_eq!(r.tier.worker().writes(), 0);
        assert!(r.tier.counts().budget > 0);
        assert_eq!(r.pool_available(), 64);
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `prompt_page_disk_test.zig:393`: a process restart reuses
    /// durable cuts and another checkpoint with the same shape stays cold.
    #[test]
    fn a_process_restart_reuses_durable_cuts_and_another_checkpoint_with_the_same_shape_stays_cold() {
        let root = tmp_root("restart");
        let q = Query::of(&PROMPT_A);
        {
            let mut r = Rig::open(&root, identity_base()).unwrap();
            r.keep(&q, 16);
            r.flush().unwrap();
            r.close();
        }
        {
            let mut other = identity_base();
            other.checkpoint[31] ^= 1;
            let mut r = Rig::open(&root, other).unwrap();
            assert_eq!(r.begin(&q).unwrap(), 0);
            assert_eq!(r.fake.borrow().imports, 0);
            r.close();
        }
        {
            let mut r = Rig::open(&root, identity_base()).unwrap();
            assert_eq!(r.begin(&q).unwrap(), 16);
            assert_eq!(r.fake.borrow().live.hash, hash(&PROMPT_A[..16]));
            r.close();
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `prompt_page_disk_test.zig:419`: consecutive pages retain one
    /// name as a grid-scheduled conversation grows.
    #[test]
    fn consecutive_pages_retain_one_name_as_a_grid_scheduled_conversation_grows() {
        use tensorfold_core::rows_chain::{self, Keying};
        let mut a_names = [[0u8; 32]; 2];
        let mut b_names = [[0u8; 32]; 4];
        let key = Keying {
            identity: 0,
            context: Some([0x57u8; 32]),
            block: 4,
            grid: 8,
            planned: true,
            ..Keying::default()
        };
        rows_chain::blocks(key, &PROMPT_A, &[], &[], 8, 0, 2, &mut a_names);
        rows_chain::blocks(key, &PROMPT_A, &[], &[], 16, 0, 4, &mut b_names);
        assert_eq!(&a_names[..], &b_names[..2]);
    }

    /// Mirrors `prompt_page_disk_test.zig:465`: lookup extends a surviving
    /// VRAM prefix and uploads only consecutive missing pages.
    #[test]
    fn lookup_extends_a_surviving_vram_prefix_and_uploads_only_consecutive_missing_pages() {
        let root = tmp_root("prefix");
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let q = Query::of(&PROMPT_A);
        r.keep(&q, 16);
        r.flush().unwrap();
        r.keep(&q, 8);
        r.flush().unwrap();
        r.evict(&q).unwrap();
        assert_eq!(r.s.find_prompt(&q).unwrap().at, 8);
        assert_eq!(r.begin(&q).unwrap(), 16);
        assert_eq!(r.fake.borrow().imports, 2);
        assert_eq!(r.fake.borrow().live.hash, hash(&PROMPT_A[..16]));
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The lane queue's page-disk seam over the rig's tier and store.
    struct TierQueue(Rc<RefCell<Rig>>);

    impl PageDiskQueue for TierQueue {
        fn sweep(&self, named: &dyn Fn(Name) -> bool) {
            self.0.borrow().tier.sweep(named);
        }

        fn request_name(&self, q: &Query<'_>) -> Name {
            let rig = self.0.borrow();
            rig.tier.request_name(&rig.s, q)
        }

        fn prefetch(&self, q: &Query<'_>) {
            let mut rig = self.0.borrow_mut();
            let Rig { s, tier, .. } = &mut *rig;
            tier.prefetch(s, q);
        }
    }

    /// Mirrors `prompt_page_disk_test.zig:429`: the actual lane queue starts a
    /// salt-keyed prefetch without a legacy snapshot cache.
    #[test]
    fn the_actual_lane_queue_starts_a_salt_keyed_prefetch_without_a_legacy_snapshot_cache() {
        let root = tmp_root("lane-queue");
        let r = Rc::new(RefCell::new(Rig::open(&root, identity_base()).unwrap()));
        let mut q = Query::of(&PROMPT_A);
        q.salt = Some(9);
        {
            let mut rig = r.borrow_mut();
            rig.keep(&q, 16);
            rig.flush().unwrap();
            rig.evict(&q).unwrap();
        }
        let host =
            LaneHost::test_host(2).with_page_disk(Box::new(TierQueue(Rc::clone(&r))));
        let request = Box::new(Request {
            prompt: &PROMPT_A,
            max_tokens: 8,
            salted: true,
            cache_salt: 9,
            ..Request::default()
        });
        let job = host.test_job(1, request);
        host.test_push_queued(&job);
        super::super::lane_host_fetch::queue(&host);
        let (page_looked, page_name) = {
            let j = job.lock().unwrap();
            (j.fetch.page_looked, j.fetch.page_name)
        };
        assert!(page_looked);
        let want = {
            let rig = r.borrow();
            rig.tier.request_name(&rig.s, &q)
        };
        assert_eq!(Some(want), page_name);
        let until = clock::now_ns() + 1_000_000_000;
        while !r.borrow().tier.worker().idle() && clock::now_ns() < until {
            clock::nap();
        }
        let name = page_name.unwrap();
        {
            let rig = r.borrow();
            assert!(rig.tier.worker().read_job(name).unwrap().is_done());
            assert_eq!(rig.fake.borrow().imports, 0);
        }
        assert_eq!(16, r.borrow_mut().begin(&q).unwrap());
        drop(host);
        drop(job);
        let rig = match Rc::try_unwrap(r) {
            Ok(v) => v.into_inner(),
            Err(_) => panic!("the host still holds the page-disk seam"),
        };
        rig.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    // Skipped walks from `prompt_page_disk_test.zig`:
    //
    // * `:488` Windows refusal is exercised by `page_disk_startup_test`.
}
