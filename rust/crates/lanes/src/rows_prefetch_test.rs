//! Disk states read ahead: restores equal to synchronous ones and fresh
//! passes, freed once, bounded, falling back.
//!
//! Port of `zig/src/core/rows_prefetch_test.zig` (476 lines): the walks that
//! need no Gate reader injection are mirrored here (read-ahead restore
//! equality, shared immutable blocks read once, garbled-file fallback and
//! limits parsing).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_io::{nap, now_ns};
    use crate::rows_prefetch::{self, Limits, Phase, Prefetch};
    use crate::rows_store::{self, Options, Spill};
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
    fn written_with_tail(dir: &str, c: u32, changed: Option<u32>) -> Vec<u32> {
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
        assert_eq!(0, left, "SeedNotWritten");
        assert!(store.disk.as_ref().unwrap().best(&next, &[], &[], 0).is_some());
        store.clear();
        next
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
}
