//! Disk states read ahead: restores equal to synchronous ones and fresh
//! passes, freed once, bounded, falling back.
//!
//! Port of `zig/src/core/rows_prefetch_test.zig` (476 lines): nine of its ten
//! walks are mirrored here (all except the file-IO Gate unfinished async
//! seed walk).

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_async_fixture::Gate as SeedGate;
    use crate::rows_io::{nap, now_ns};
    use crate::rows_prefetch::{self, Limits, Phase, Prefetch, Read};
    use crate::rows_slice::IDLE_SLICE_NS;
    use crate::rows_store::{self, Error, Options, Rows, Spill};
    use tensorfold_core::rows_chain;
    use tensorfold_core::rows_file::{self, Kind};

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        }
    }

    fn options(dir: &str) -> Options {
        Options {
            root: dir.to_string(),
            identity: 7,
            cap: 1 << 34,
            floor: 0,
            daily: 1 << 40,
            lookahead: 1,
            spill: Spill::Off,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-prefetch-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    fn prompt(c: u32, n: u32) -> Vec<u32> {
        (0..n).map(|i| 50_000 + c * 10_000 + i).collect()
    }

    fn request(f: &Fake, store: &mut Store<Fake>, p: &[u32], history: u32) -> (u32, u64) {
        f.with(|x| x.prompt = p.to_vec());
        let (starts, spans) = {
            let x = f.0.borrow();
            (x.starts.clone(), x.spans.clone())
        };
        let plan = store.begin(p, history, &[], &starts, std::ptr::null_mut(), &spans);
        let mut fam = f.clone();
        let sum = fam.pass(store, &plan);
        (plan.from, sum)
    }

    /// Conversation `c`'s state at 1400 tokens written under `dir` (beside
    /// what is there); its next turn's prompt.
    fn try_written_with_tail(
        dir: &str,
        c: u32,
        changed: Option<u32>,
    ) -> Result<Vec<u32>, &'static str> {
        let mut turn1 = prompt(c, 1500);
        if let Some(tok) = changed {
            turn1[1350] = tok;
        }
        let f = Fake::default();
        let mut store = Store::new(f.clone(), rules(), 1 << 30);
        let mut o = options(dir);
        o.sync_writes = true;
        rows_store::attach(&mut store, o).unwrap();
        let _ = request(&f, &mut store, &turn1, 1400);
        let mut next = turn1[..1401].to_vec();
        next.extend_from_slice(&[9, 8, 7, 6]);
        let left = store.rows_drain(now_ns() + 60_000_000_000);
        if left != 0 || store.disk.as_ref().unwrap().best(&next, &[], &[], 0).is_none() {
            store.clear();
            return Err("SeedNotWritten");
        }
        store.clear();
        Ok(next)
    }

    fn written_with_tail(dir: &str, c: u32, changed: Option<u32>) -> Vec<u32> {
        try_written_with_tail(dir, c, changed).expect("the seed published")
    }

    fn written(dir: &str, c: u32) -> Vec<u32> {
        written_with_tail(dir, c, None)
    }

    struct Server {
        f: Fake,
        store: Store<Fake>,
    }

    impl Server {
        fn open(dir: &str) -> Server {
            let f = Fake::default();
            let mut store = Store::new(f.clone(), rules(), 1 << 30);
            rows_store::attach(&mut store, options(dir)).unwrap();
            Server { f, store }
        }

        fn close(mut self) {
            self.store.clear();
        }

        /// A read ahead of the state `p`'s next request would restore.
        fn start(&mut self, f: &Prefetch, p: &[u32]) -> Option<rows_chain::Name> {
            let i = rows_prefetch::choose(&mut self.store, p, &[], &[])?;
            let Store { disk, family, .. } = &mut self.store;
            let r = disk.as_mut().unwrap();
            f.start(r, family, i)
        }

        fn request(&mut self, p: &[u32], history: u32) -> (u32, u64) {
            request(&self.f, &mut self.store, p, history)
        }
    }

    fn settled(f: &Prefetch, name: rows_chain::Name) -> Option<Phase> {
        let until = now_ns() + 5_000_000_000;
        loop {
            let phase = f.phase_of(name);
            if phase.is_none() || matches!(phase, Some(Phase::Ready | Phase::Failed)) {
                return phase;
            }
            if now_ns() >= until {
                return phase;
            }
            nap();
        }
    }

    /// Every file under `dir` removed: a restore that still succeeds read
    /// nothing on the engine thread.
    fn empty_dir(dir: &str) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            if e.file_type().is_ok_and(|t| t.is_file()) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }

    static OPEN: AtomicBool = AtomicBool::new(false);
    static ENTERED: AtomicU32 = AtomicU32::new(0);
    static FAIL: AtomicBool = AtomicBool::new(false);
    /// The walks using the shared `Gate` reader run one at a time.
    static GATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Gate;

    impl Gate {
        fn reset(fails: bool) {
            OPEN.store(false, Ordering::Release);
            ENTERED.store(0, Ordering::Release);
            FAIL.store(fails, Ordering::Release);
        }

        fn reader(f: &Prefetch, rd: &Read) -> Result<(Vec<u8>, u64), Error> {
            ENTERED.fetch_add(1, Ordering::AcqRel);
            while !OPEN.load(Ordering::Acquire) {
                nap();
            }
            if FAIL.load(Ordering::Acquire) {
                return Err(Error::RowsRead);
            }
            f.read_files(rd)
        }

        fn reached(n: u32) {
            let until = now_ns() + 5_000_000_000;
            while ENTERED.load(Ordering::Acquire) < n {
                assert!(now_ns() < until, "GateTimedOut");
                nap();
            }
        }
    }

    fn until_freed(f: &Prefetch, n: u64) {
        let until = now_ns() + 5_000_000_000;
        while f.snapshot().counts.freed < n {
            assert!(now_ns() < until, "PrefetchTimedOut");
            nap();
        }
    }

    /// Mirrors `rows_prefetch_test.zig:152`.
    #[test]
    fn a_seed_that_cannot_publish_reports_seed_not_written() {
        let dir = root("seed-failed");
        let turn1 = prompt(1, 1500);
        let dest = {
            let mut fam = Fake::default();
            let r = Rows::open(&mut fam, options(&dir)).unwrap();
            let name = rows_chain::state(r.keying, &turn1[..1401], &[], &[], 1400);
            let hex = rows_chain::hex(&name);
            let stem = std::str::from_utf8(&hex).unwrap();
            rows_file::path(&r.dir, stem, ".st", false)
        };
        std::fs::create_dir(&dest).unwrap();
        assert_eq!(Err("SeedNotWritten"), try_written_with_tail(&dir, 1, None));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_prefetch_test.zig:205`.
    #[test]
    fn a_state_read_ahead_restores_equal_to_a_synchronous_read_and_to_a_fresh_pass() {
        let dir = root("equal");
        let again = written(&dir, 1);
        let (want, read_bytes) = {
            let mut sync = Server::open(&dir);
            let want = sync.request(&again, 1404);
            let bytes = sync.store.disk.as_ref().unwrap().counts.read;
            sync.close();
            (want, bytes)
        };
        assert_eq!(1400, want.0);
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(r, Limits::default()).expect("a prefetcher")
        };
        let name = x.start(&f, &again).expect("read ahead");
        assert_eq!(Some(Phase::Ready), settled(&f, name));
        empty_dir(&x.store.disk.as_ref().unwrap().dir);
        let got = x.request(&again, 1404);
        assert_eq!(1400, got.0);
        assert!(x.f.0.borrow().restored_ok);
        assert_eq!(want.1, got.1);
        assert_eq!(fresh(&again), got.1);
        let r = x.store.disk.as_ref().unwrap();
        assert_eq!(1, r.counts.reads);
        assert_eq!(read_bytes, r.counts.read);
        assert_eq!(1, f.snapshot().counts.used);
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_prefetch_test.zig:237`.
    #[test]
    fn distinct_queued_restores_read_their_shared_immutable_blocks_from_disk_only_once() {
        let dir = root("shared-blocks");
        let first = written(&dir, 1);
        let second = written_with_tail(&dir, 1, Some(17));
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(
                r,
                Limits {
                    reads: 2,
                    ..Limits::default()
                },
            )
            .expect("a prefetcher")
        };
        let one = x.start(&f, &first).expect("read ahead");
        let two = x.start(&f, &second).expect("read ahead");
        assert_ne!(one, two);
        assert_eq!(Some(Phase::Ready), settled(&f, one));
        assert_eq!(Some(Phase::Ready), settled(&f, two));
        let first_plan = {
            let r = x.store.disk.as_ref().unwrap();
            let idx = r.find(one).unwrap();
            let mut fam = x.f.clone();
            rows_prefetch::Plan::of(r, &mut fam, &r.states[idx]).unwrap()
        };
        let second_plan = {
            let r = x.store.disk.as_ref().unwrap();
            let idx = r.find(two).unwrap();
            let mut fam = x.f.clone();
            rows_prefetch::Plan::of(r, &mut fam, &r.states[idx]).unwrap()
        };
        let mut full_disk: u64 = 0;
        let mut shared_disk: u64 = 0;
        for piece in &second_plan.pieces {
            let hex = rows_chain::hex(&piece.name);
            let stem = std::str::from_utf8(&hex).unwrap();
            let path = rows_file::path(
                &x.store.disk.as_ref().unwrap().dir,
                stem,
                rows_prefetch::ext(piece.kind),
                false,
            );
            let opened = rows_file::open(&path, piece.kind, Some(piece.name)).unwrap();
            let bytes = opened.trailer.payload
                + opened.trailer.meta
                + std::mem::size_of::<rows_file::Trailer>() as u64;
            full_disk += bytes;
            if piece.kind != Kind::Block {
                continue;
            }
            if first_plan
                .pieces
                .iter()
                .any(|earlier| earlier.kind == Kind::Block && earlier.name == piece.name)
            {
                shared_disk += bytes;
            }
        }
        assert!(shared_disk > 0 && shared_disk < full_disk);
        empty_dir(&x.store.disk.as_ref().unwrap().dir);
        let got = x.request(&second, 1404);
        assert_eq!(1400, got.0);
        assert!(x.f.0.borrow().restored_ok);
        assert_eq!(fresh(&second), got.1);
        assert_eq!(
            full_disk - shared_disk,
            x.store.disk.as_ref().unwrap().counts.read
        );
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors the second half of `rows_prefetch_test.zig:325`: a file that
    /// fails its check falls back to the synchronous read.
    #[test]
    fn a_file_that_fails_its_check_falls_back_to_the_synchronous_read() {
        let dir = root("garbled");
        let again = written(&dir, 1);
        let mut x = Server::open(&dir);
        let path = {
            let r = x.store.disk.as_ref().unwrap();
            let block = *r.blocks.keys().next().expect("a block");
            let hex = rows_chain::hex(&block);
            let stem = std::str::from_utf8(&hex).unwrap();
            rows_file::path(&r.dir, stem, ".blk", false)
        };
        use std::io::{Seek, SeekFrom, Write};
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.seek(SeekFrom::Start(100)).unwrap();
        file.write_all(b"X").unwrap();
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(r, Limits::default()).expect("a prefetcher")
        };
        let name = x.start(&f, &again).expect("read ahead");
        assert_eq!(Some(Phase::Failed), settled(&f, name));
        let got = x.request(&again, 1404); // the synchronous read finds the garbled block
        assert_eq!(0, got.0);
        assert_eq!(fresh(&again), got.1);
        let r = x.store.disk.as_ref().unwrap();
        assert_eq!(1, r.counts.failed);
        assert!(r.best(&again, &[], &[], 0).is_none());
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_prefetch_test.zig:468` (the test's limits parser).
    #[test]
    fn tensorfold_restore_prefetch_limits_are_whole_numbers_and_anything_else_keeps_the_default() {
        let d = Limits::default();
        assert_eq!(d, Limits::from_text("", "", ""));
        assert_eq!(d, Limits::from_text("x", "-1", "1.5"));
        let l = Limits::from_text("0", "3", "250");
        assert_eq!(0, l.reads);
        assert_eq!(3 << 30, l.bytes);
        assert_eq!(250 * 1_000_000, l.wait_ns);
    }
    /// Mirrors `rows_prefetch_test.zig:286`.
    #[test]
    fn cancellation_before_during_and_after_the_read_frees_each_read_exactly_once() {
        let _gate_lock = GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = root("cancel");
        let one = written(&dir, 1);
        let two = written(&dir, 2);
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(r, Limits::default()).expect("a prefetcher")
        };
        f.set_reader(Some(Gate::reader));
        Gate::reset(false);
        let n1 = x.start(&f, &one).expect("read ahead");
        let _ = x.start(&f, &two).expect("read ahead");
        Gate::reached(1); // the first is reading, the second queued behind it
        f.sweep(&|name| name == n1); // before: the queued one's request went
        assert_eq!(1, f.snapshot().counts.freed);
        f.sweep(&|_| false); // during: the reading one's request went
        assert_eq!(1, f.snapshot().counts.freed);
        f.set_limits(Limits {
            reads: 1,
            ..Limits::default()
        });
        assert!(x.start(&f, &one).is_none()); // a cancelled read keeps its permit until the syscall returns
        OPEN.store(true, Ordering::Release);
        until_freed(&f, 2);
        let n3 = x.start(&f, &one).expect("read ahead"); // after: read in full, then its request went
        assert_eq!(Some(Phase::Ready), settled(&f, n3));
        f.sweep(&|_| false);
        let c = f.snapshot().counts;
        assert_eq!(3, c.made);
        assert_eq!(3, c.freed);
        assert_eq!(3, c.cancelled);
        assert_eq!(0, c.used);
        assert_eq!(0, x.f.0.borrow().live); // no kept state was made for a read that went
        assert_eq!(0, f.snapshot().held_reads);
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors the first half of `rows_prefetch_test.zig:325`: a failed read
    /// falls back to the synchronous read.
    #[test]
    fn a_failed_read_falls_back_to_the_synchronous_read() {
        let _gate_lock = GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = root("failed");
        let again = written(&dir, 1);
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(r, Limits::default()).expect("a prefetcher")
        };
        f.set_reader(Some(Gate::reader));
        Gate::reset(true);
        OPEN.store(true, Ordering::Release);
        let name = x.start(&f, &again).expect("read ahead");
        assert_eq!(Some(Phase::Failed), settled(&f, name));
        let got = x.request(&again, 1404); // read from disk at admission, as before
        assert_eq!(1400, got.0);
        assert!(x.f.0.borrow().restored_ok);
        assert_eq!(fresh(&again), got.1);
        assert_eq!(0, x.store.disk.as_ref().unwrap().counts.failed);
        let c = f.snapshot().counts;
        assert_eq!(1, c.failed);
        assert_eq!(0, c.used);
        assert_eq!(c.made, c.freed);
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_prefetch_test.zig:374`.
    #[test]
    fn two_requests_for_one_state_read_it_once_and_the_second_resumes_the_firsts_restore() {
        let _gate_lock = GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = root("twice");
        let again = written(&dir, 1);
        let mut other = again[..1401].to_vec();
        other.extend_from_slice(&[5, 5, 5]);
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(r, Limits::default()).expect("a prefetcher")
        };
        f.set_reader(Some(Gate::reader));
        Gate::reset(false);
        let n1 = x.start(&f, &again).expect("read ahead");
        let n2 = x.start(&f, &other).expect("read ahead");
        assert_eq!(n1, n2);
        assert!(f.pending(n1));
        OPEN.store(true, Ordering::Release);
        assert_eq!(Some(Phase::Ready), settled(&f, n1));
        assert_eq!(1, ENTERED.load(Ordering::Acquire));
        let got1 = x.request(&again, 1404);
        let got2 = x.request(&other, 1403);
        assert_eq!(1400, got1.0);
        assert_eq!(1400, got2.0);
        assert!(x.f.0.borrow().restored_ok);
        assert_eq!(fresh(&again), got1.1);
        assert_eq!(fresh(&other), got2.1);
        assert_eq!(1, x.store.disk.as_ref().unwrap().counts.reads);
        let c = f.snapshot().counts;
        assert_eq!(1, c.made);
        assert_eq!(1, c.used);
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_prefetch_test.zig:410`.
    #[test]
    fn a_read_not_finished_at_admission_goes_and_the_state_is_read_there_as_before() {
        let _gate_lock = GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = root("late");
        let again = written(&dir, 1);
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(
                r,
                Limits {
                    wait_ns: 0,
                    ..Limits::default()
                },
            )
            .expect("a prefetcher")
        };
        f.set_reader(Some(Gate::reader));
        Gate::reset(false);
        let name = x.start(&f, &again).expect("read ahead");
        Gate::reached(1);
        assert!(!f.pending(name)); // past its bound: the request stops waiting, counted once
        assert!(!f.pending(name));
        assert_eq!(1, f.snapshot().counts.timeouts);
        let got = x.request(&again, 1404);
        assert_eq!(1400, got.0);
        assert!(x.f.0.borrow().restored_ok);
        assert_eq!(fresh(&again), got.1);
        OPEN.store(true, Ordering::Release);
        until_freed(&f, 1);
        let c = f.snapshot().counts;
        assert_eq!(0, c.used);
        assert_eq!(1, c.made);
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_prefetch_test.zig:441`.
    #[test]
    fn reads_and_bytes_held_are_bounded_and_0_reads_is_off_with_no_thread() {
        let dir = root("bounds");
        let one = written(&dir, 1);
        let two = written(&dir, 2);
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(
                r,
                Limits {
                    reads: 1,
                    ..Limits::default()
                },
            )
            .expect("a prefetcher")
        };
        assert!(x.start(&f, &one).is_some());
        assert!(x.start(&f, &one).is_some()); // joining the same state takes no other read
        assert!(x.start(&f, &two).is_none());
        f.stop();
        f.set_limits(Limits {
            bytes: 1,
            ..Limits::default()
        });
        assert!(x.start(&f, &one).is_none());
        f.set_limits(Limits {
            reads: 0,
            ..Limits::default()
        });
        assert!(!f.on() && x.start(&f, &two).is_none());
        assert!(!f.has_thread());
        let c = f.snapshot().counts;
        assert_eq!(1, c.made);
        assert_eq!(1, c.freed);
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// Mirrors `rows_prefetch_test.zig:173`.
    #[test]
    fn an_unfinished_async_seed_has_no_state_or_reader_after_reopen() {
        let dir = root("seed-late");
        let turn1 = prompt(1, 1500);
        let mut next = turn1[..1401].to_vec();
        next.extend_from_slice(&[9, 8, 7, 6]);
        {
            let mut x = Server::open(&dir);
            let gate = SeedGate::default();
            let _ = x.request(&turn1, 1400);
            x.store.disk.as_mut().unwrap().file_io = gate.io();
            assert!(x.store.rows_step(IDLE_SLICE_NS));
            SeedGate::wait(&gate.entered).unwrap();
            let left = x.store.rows_drain(now_ns() + 20_000_000);
            gate.release.store(true, Ordering::Release);
            SeedGate::wait(&gate.left).unwrap();
            assert_eq!(1, left);
            x.close();
        }
        let mut x = Server::open(&dir);
        let f = {
            let r = x.store.disk.as_mut().unwrap();
            rows_prefetch::make(r, Limits::default()).expect("a prefetcher")
        };
        assert!(x.start(&f, &next).is_none());
        assert!(!f.has_thread());
        x.close();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
