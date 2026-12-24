//! The rows store's end-to-end walks over the prompt-cache store and the
//! host-memory fake family (mirroring `rows_test.zig`'s first three).

#[cfg(test)]
mod tests {
    use crate::rows_store::{attach, Options};
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::{Fake, fresh};
    use std::path::PathBuf;

    fn rules() -> Rules {
        Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Rules::default() }
    }

    fn options(root: &str) -> Options {
        Options {
            root: root.to_string(),
            identity: 7,
            cap: 1 << 34,
            floor: 0,
            daily: 1 << 40,
            lookahead: 1,
            sync_writes: true,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "tf-rows-store-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn prompt(head: u32, c: u32, n: u32) -> Vec<u32> {
        (0..head + n)
            .map(|i| {
                if i < head {
                    1000 + (i * 7 % 997)
                } else {
                    50_000 + c * 10_000 + i
                }
            })
            .collect()
    }

    fn open(root: &str) -> (Fake, Store<Fake>) {
        let family = Fake::default();
        let mut store = Store::new(family.clone(), rules(), 1 << 30);
        attach(&mut store, options(root)).unwrap();
        (family, store)
    }

    fn request(
        family: &Fake,
        store: &mut Store<Fake>,
        p: &[u32],
        history: u32,
    ) -> (u32, u64) {
        family.with(|f| f.prompt = p.to_vec());
        let starts = family.0.borrow().starts.clone();
        let spans = family.0.borrow().spans.clone();
        let plan = store.begin(p, history, &[], &starts, std::ptr::null_mut(), &spans);
        let mut fam = family.clone();
        let sum = fam.pass(store, &plan);
        (plan.from, sum)
    }

    /// Mirrors `rows_test.zig:40`: a conversation's states outlive the server;
    /// a restart resumes from disk, equal to a fresh pass.
    #[test]
    fn a_conversations_states_outlive_the_server_and_a_restart_resumes_equal() {
        let dir = root("restart");
        let dir_s = dir.to_str().unwrap();
        let turn1 = prompt(0, 1, 1500);
        {
            let (family, mut store) = open(dir_s);
            let (_, sum) = request(&family, &mut store, &turn1, 1400);
            assert_eq!(sum, fresh(&turn1));
            assert!(store.rows_pending());
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
            let r = store.disk.as_ref().unwrap();
            assert_eq!(r.states.len(), 1);
            // 1400 tokens: 5 blocks of 256, and the ring's 1024..1280
            assert_eq!(r.blocks.len(), 6);
        }
        let (family, mut store) = open(dir_s);
        {
            let r = store.disk.as_ref().unwrap();
            assert_eq!(r.states.len(), 1);
        }
        let mut turn2 = turn1[..1401].to_vec();
        turn2.extend_from_slice(&[9, 8, 7, 6]);
        let (from, sum) = request(&family, &mut store, &turn2, 1404);
        assert_eq!(from, 1400);
        assert!(family.0.borrow().restored_ok);
        assert_eq!(sum, fresh(&turn2));
        assert_eq!(store.disk.as_ref().unwrap().counts.reads, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:79`: a disk read takes a snapshot slot; with
    /// every slot held it frees one first, with none it reads nothing.
    #[test]
    fn a_disk_read_takes_a_snapshot_slot() {
        let dir = root("slots");
        let dir_s = dir.to_str().unwrap();
        let turn1 = prompt(0, 1, 1500);
        {
            let (family, mut store) = open(dir_s);
            let _ = request(&family, &mut store, &turn1, 1400);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        }
        let mut turn2 = turn1[..1401].to_vec();
        turn2.extend_from_slice(&[9, 8, 7, 6]);
        for most in [0usize, 1] {
            let family = Fake::default();
            family.with(|f| f.slots = Some(most));
            let mut store = Store::new(family.clone(), rules(), 1 << 30);
            attach(&mut store, options(dir_s)).unwrap();
            store.most = most;
            if most == 1 {
                let other = prompt(0, 2, 1200);
                let _ = request(&family, &mut store, &other, 1100);
                assert_eq!(store.entries.len(), 1);
            }
            let (from, sum) = request(&family, &mut store, &turn2, 1404);
            assert_eq!(from, if most == 0 { 0 } else { 1400 });
            assert_eq!(sum, fresh(&turn2));
            assert_eq!(store.disk.as_ref().unwrap().counts.reads, most as u64);
            assert!(store.entries.len() <= most);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:119`: ten conversations with one head store its
    /// blocks once.
    #[test]
    fn ten_conversations_with_one_head_store_its_blocks_once() {
        let dir = root("head");
        let dir_s = dir.to_str().unwrap();
        let (family, mut store) = open(dir_s);
        for c in 0..10u32 {
            let p = prompt(2048, c, 600);
            let _ = request(&family, &mut store, &p, 2600);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        }
        let r = store.disk.as_ref().unwrap();
        assert_eq!(r.states.len(), 10);
        // the head's 7 once (its 8th reads token 2048), each tail's 3 and 2 of
        // its ring
        assert_eq!(r.blocks.len(), 7 + 10 * 5);
        let named: u64 = r.states.iter().map(|st| st.rows).sum();
        let stored: u64 = r.blocks.values().map(|b| b.bytes).sum();
        assert!(stored * 2 < named); // the head written once, named ten times
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// Mirrors `rows_test.zig:189`: decoded spans and a planned family's
    /// chunk starts must match for a disk state to resume.
    #[test]
    fn decoded_spans_and_planned_starts_must_match_to_resume() {
        let dir = root("spans");
        let dir_s = dir.to_str().unwrap();
        let planned = Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            planned: true,
            ..Rules::default()
        };
        let mut o = options(dir_s);
        o.planned = true;
        let p = prompt(0, 4, 1300);
        {
            let family = Fake::default();
            family.with(|f| {
                f.planned = true;
                f.starts = vec![512, 1024, 1200];
                f.spans = vec![[300, 340]];
            });
            let mut store = Store::new(family.clone(), planned, 1 << 30);
            attach(&mut store, o.clone()).unwrap();
            let _ = request(&family, &mut store, &p, 1200);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
            assert_eq!(store.disk.as_ref().unwrap().states.len(), 1);
        }
        let cases: [(Vec<u32>, Vec<[u32; 2]>, u32); 4] = [
            (vec![512, 1024, 1200], vec![[300, 340]], 1200),
            (vec![512, 1024, 1200], vec![], 0),
            (vec![512, 1000, 1200], vec![[300, 340]], 0),
            (vec![512, 1024], vec![[300, 340]], 0),
        ];
        for (starts, spans, want_from) in cases {
            let family = Fake::default();
            family.with(|f| {
                f.planned = true;
                f.starts = starts.clone();
                f.spans = spans.clone();
            });
            let mut store = Store::new(family.clone(), planned, 1 << 30);
            attach(&mut store, o.clone()).unwrap();
            let (from, sum) = request(&family, &mut store, &p, 1299);
            assert_eq!(from, want_from);
            assert!(family.0.borrow().restored_ok);
            assert_eq!(sum, fresh(&p));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:302`: an entry evicted before its write leaves
    /// the queue; once written, an eviction costs nothing.
    #[test]
    fn an_entry_evicted_before_its_write_leaves_the_queue() {
        let dir = root("evict");
        let dir_s = dir.to_str().unwrap();
        let family = Fake::default();
        let one = prompt(0, 5, 700);
        let budget =
            crate::prompt_cache::Snapshots::bytes(&family, 600) + 1000;
        let mut store = Store::new(family.clone(), rules(), budget);
        attach(&mut store, options(dir_s)).unwrap();
        let _ = request(&family, &mut store, &one, 600);
        let _ = store.rows_step(40_000_000); // its job starts
        assert!(store.disk.as_ref().unwrap().job.is_some());
        let two = prompt(0, 6, 700);
        let _ = request(&family, &mut store, &two, 600); // first goes from RAM mid-write
        assert!(store.disk.as_ref().unwrap().job.is_none());
        let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        assert_eq!(store.disk.as_ref().unwrap().states.len(), 1);
        let _ = request(&family, &mut store, &one, 600); // second goes; first was on disk
        let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        assert_eq!(store.disk.as_ref().unwrap().states.len(), 2);
        let mut again = two[..601].to_vec();
        again.extend_from_slice(&[1, 2]);
        let (from, sum) = request(&family, &mut store, &again, 602);
        assert_eq!(from, 600);
        assert!(family.0.borrow().restored_ok);
        assert_eq!(sum, fresh(&again));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:336`: a step writes one block at most, and a
    /// state's own file goes out in pieces.
    #[test]
    fn a_step_writes_one_block_at_most() {
        let dir = root("steps");
        let dir_s = dir.to_str().unwrap();
        let (family, mut store) = open(dir_s);
        let _ = request(&family, &mut store, &prompt(0, 7, 1100), 1030);
        let mut steps: usize = 0;
        let mut blocks: usize = 0;
        while store.rows_step(40_000_000) {
            steps += 1;
            let now = store.disk.as_ref().unwrap().blocks.len();
            assert!(now <= blocks + 1);
            blocks = now;
        }
        assert_eq!(blocks, 6);
        assert_eq!(steps, 1 + 6 + 1 + 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:362`: past the cap a state goes by value, and
    /// past today's write budget a state stays in RAM.
    #[test]
    fn past_the_cap_and_daily_budget() {
        let dir = root("cap");
        let dir_s = dir.to_str().unwrap();
        let (family, mut store) = open(dir_s);
        for c in 0..4u32 {
            let _ = request(&family, &mut store, &prompt(0, 10 + c, 1100), 1000);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
            if c == 0 {
                let r = store.disk.as_mut().unwrap();
                r.cap = r.held() * 5 / 2;
            }
            let r = store.disk.as_ref().unwrap();
            assert!(r.held() <= r.cap);
        }
        {
            let r = store.disk.as_ref().unwrap();
            assert!(r.states.len() < 4 && !r.states.is_empty());
            assert!(r.counts.evicted > 0);
        }
        let skipped = store.disk.as_ref().unwrap().counts.skipped;
        store.disk.as_mut().unwrap().daily = 0;
        let p = prompt(0, 20, 1100);
        let (_, sum) = request(&family, &mut store, &p, 1000);
        assert_eq!(sum, fresh(&p));
        let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        assert_eq!(store.disk.as_ref().unwrap().counts.skipped, skipped + 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:392`: a read that costs more than prefilling
    /// the tokens it saves is not made.
    #[test]
    fn a_read_more_expensive_than_prefill_is_not_made() {
        use crate::rows_read::ResumeFrom;
        let dir = root("worth");
        let dir_s = dir.to_str().unwrap();
        let p = prompt(0, 8, 1100);
        {
            let (family, mut store) = open(dir_s);
            let _ = request(&family, &mut store, &p, 1000);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        }
        let (family, mut store) = open(dir_s);
        {
            let r = store.disk.as_mut().unwrap();
            r.read_rate = 1000.0;
            r.prefill_rate = 1e6;
        }
        let x = crate::rows_read::resumable(&mut store, &p, &[], &[]);
        assert_eq!(x.disk, 1000);
        assert_eq!(x.from, ResumeFrom::None);
        assert!(x.seconds < 0.01);
        let (from, sum) = request(&family, &mut store, &p, 1099);
        assert_eq!(from, 0);
        assert_eq!(sum, fresh(&p));
        assert_eq!(store.disk.as_ref().unwrap().counts.reads, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:427`: states past the ring's window keep its
    /// last rows in blocks of their own, read back equal.
    #[test]
    fn states_past_the_ring_window_read_back_equal() {
        let dir = root("ring");
        let dir_s = dir.to_str().unwrap();
        let p = prompt(0, 9, 3000);
        {
            let (family, mut store) = open(dir_s);
            for h in [1030u32, 2600] {
                let _ = request(&family, &mut store, &p[..h as usize + 5], h);
            }
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
            assert_eq!(store.disk.as_ref().unwrap().states.len(), 2);
        }
        let (family, mut store) = open(dir_s);
        let (from, sum) = request(&family, &mut store, &p, 2999);
        assert_eq!(from, 2600);
        assert!(family.0.borrow().restored_ok);
        assert_eq!(sum, fresh(&p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:459`: TF_IMPRINT_VERIFY's read-back finds every
    /// written state byte-equal to the kept state it came from.
    #[test]
    fn verify_reads_every_written_state_back_byte_equal() {
        let dir = root("verify");
        let dir_s = dir.to_str().unwrap();
        let (family, mut store) = open(dir_s);
        store.disk.as_mut().unwrap().verify = true;
        for h in [700u32, 1300] {
            let _ = request(&family, &mut store, &prompt(300, 2, h + 5), h);
        }
        let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        let r = store.disk.as_ref().unwrap();
        assert!(r.states.len() >= 2);
        assert_eq!(r.counts.verified, r.states.len() as u64);
        assert_eq!(r.counts.differed, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:149`: a block that fails its check is forgotten
    /// with every state naming it, and the turn reads its tokens again.
    #[test]
    fn a_bad_block_is_forgotten_with_its_states() {
        let dir = root("check");
        let dir_s = dir.to_str().unwrap();
        let p = prompt(0, 3, 900);
        {
            let (family, mut store) = open(dir_s);
            let _ = request(&family, &mut store, &p, 800);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
            let r = store.disk.as_ref().unwrap();
            let stem = *r.blocks.keys().next().expect("a block");
            let hex = tensorfold_core::rows_chain::hex(&stem);
            let file = tensorfold_core::rows_file::path(
                &r.dir,
                std::str::from_utf8(&hex).unwrap(),
                ".blk",
                false,
            );
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&file)
                .unwrap();
            f.seek(SeekFrom::Start(100)).unwrap();
            f.write_all(b"X").unwrap();
        }
        let (family, mut store) = open(dir_s);
        let mut p2 = p[..801].to_vec();
        p2.extend_from_slice(&[4, 4]);
        let (from, sum) = request(&family, &mut store, &p2, 802);
        assert_eq!(from, 0);
        assert_eq!(sum, fresh(&p2));
        let r = store.disk.as_ref().unwrap();
        assert!(r.states.is_empty());
        assert_eq!(r.counts.failed, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A pass as `Fake.pass` whose request names no chunk starts: the store's
    /// grid places its marks and names its states.
    ///
    /// Upstream: `rows_test.zig:253  fn gridRequest`.
    fn grid_request(
        family: &Fake,
        store: &mut Store<Fake>,
        p: &[u32],
        history: u32,
    ) -> (u32, u64) {
        family.with(|f| f.prompt = p.to_vec());
        let plan = store.begin(p, history, &[], &[], std::ptr::null_mut(), &[]);
        if plan.from == 0 {
            family.with(|f| {
                f.at = 0;
                f.sum = 0;
            });
        }
        let prompt = p.to_vec();
        let spans = family.0.borrow().spans.clone();
        let mut mi: usize = 0;
        for &t in &prompt[plan.from as usize..] {
            let at = {
                let mut f = family.0.borrow_mut();
                f.sum = f.sum.wrapping_mul(31).wrapping_add(u64::from(t));
                f.at += 1;
                f.at
            };
            while mi < plan.marks.len() && plan.marks[mi] < at {
                mi += 1;
            }
            if mi < plan.marks.len() && plan.marks[mi] == at {
                let _ = store.keep(&prompt, at, std::ptr::null_mut(), &[], &spans);
            }
        }
        (plan.from, family.0.borrow().sum)
    }

    /// A grid family's states through one writer (`sync`: the test's thread,
    /// else the I/O worker), read after a restart.
    ///
    /// Upstream: `rows_test.zig:265  fn gridRoundTrip`.
    fn grid_round_trip(sync: bool, tag: &str) {
        let dir = root(tag);
        let dir_s = dir.to_str().unwrap();
        let grid = Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            planned: true,
            grid: 512,
            ..Rules::default()
        };
        let mut o = options(dir_s);
        o.sync_writes = sync;
        o.planned = true;
        o.grid = 512;
        let p = prompt(0, 5, 1300);
        {
            let family = Fake::default();
            family.with(|f| {
                f.planned = true;
                f.starts = vec![512, 1024];
            });
            let mut store = Store::new(family.clone(), grid, 1 << 30);
            attach(&mut store, o.clone()).unwrap();
            let _ = grid_request(&family, &mut store, &p, 1200);
            let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
            let r = store.disk.as_ref().unwrap();
            assert!(!r.states.is_empty());
            for st in &r.states {
                assert_eq!(st.at % 512, 0);
                let want: &[u32] = if st.at == 1024 { &[512] } else { &[] };
                assert_eq!(st.starts.as_slice(), want);
            }
        }
        let family = Fake::default();
        family.with(|f| {
            f.planned = true;
            f.starts = vec![512, 1024];
        });
        let mut store = Store::new(family.clone(), grid, 1 << 30);
        attach(&mut store, o).unwrap();
        let mut turn2 = p[..1201].to_vec();
        turn2.extend_from_slice(&[9, 8, 7]);
        let (from, sum) = grid_request(&family, &mut store, &turn2, 1203);
        assert_eq!(from, 1024);
        assert!(family.0.borrow().restored_ok);
        assert_eq!(sum, fresh(&turn2));
        assert_eq!(store.disk.as_ref().unwrap().counts.reads, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_test.zig:294`: a grid family's requests name no chunk
    /// starts; its states go to disk on the grid and resume after a restart.
    #[test]
    fn a_grid_family_round_trips_through_the_sync_writer() {
        grid_round_trip(true, "grid");
    }

    /// Mirrors `rows_test.zig:298`: a grid family's chunk starts reach the
    /// I/O worker's writes as well.
    #[test]
    fn a_grid_family_round_trips_through_the_io_worker() {
        grid_round_trip(false, "grid-worker");
    }

    /// Mirrors `rows_test.zig:481`: a learn dir that is a regular file is
    /// refused.
    #[test]
    fn a_regular_file_as_the_root_is_refused() {
        let path = root("regular-file");
        std::fs::write(&path, b"").unwrap();
        let family = Fake::default();
        let err = crate::rows_store::Rows::open(&mut family.clone(), options(path.to_str().unwrap()))
            .err()
            .unwrap();
        assert_eq!(err, crate::rows_store::Error::RowsDir);
        let _ = std::fs::remove_file(&path);
    }

    fn starts_request(
        o: Options,
        p: &[u32],
        history: u32,
        starts: Option<Vec<u32>>,
    ) -> (u32, u64, bool, usize) {
        let grid = Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            planned: true,
            grid: 512,
            ..Rules::default()
        };
        let family = Fake::default();
        family.with(|f| {
            f.planned = true;
            f.starts = starts.clone().unwrap_or_else(|| vec![512, 1024]);
        });
        let mut store = Store::new(family.clone(), grid, 1 << 30);
        attach(&mut store, o).unwrap();
        let (from, sum) = if starts.is_none() {
            grid_request(&family, &mut store, p, history)
        } else {
            request(&family, &mut store, p, history)
        };
        let _ = store.rows_drain(crate::rows_io::now_ns() + 3_000_000_000);
        let ok = family.0.borrow().restored_ok;
        let states = store.disk.as_ref().unwrap().states.len();
        (from, sum, ok, states)
    }

    /// Mirrors `rows_test.zig:517`: a grid family's disk states pass between
    /// requests that name chunk starts and requests that name none.
    #[test]
    fn grid_states_pass_between_named_and_unnamed_starts() {
        let p = prompt(0, 6, 1300);
        let mut turn2 = p[..1201].to_vec();
        turn2.extend_from_slice(&[9, 8, 7]);
        type StartsCase = (Option<Vec<u32>>, Option<Vec<u32>>, u32);
        let cases: [StartsCase; 8] = [
            (Some(vec![512, 1024, 1200]), None, 1024),
            (Some(vec![500, 1000, 1200]), None, 0),
            (Some(vec![300, 1024, 1200]), None, 0),
            (None, Some(vec![512, 1024, 1200]), 1024),
            (None, Some(vec![512, 1100]), 0),
            (None, Some(vec![500, 1024]), 0),
            (None, None, 1024),
            (Some(vec![500, 1000, 1200]), Some(vec![500, 1000, 1200]), 1000),
        ];
        for (i, (write, read, want_from)) in cases.into_iter().enumerate() {
            let dir = root(&format!("starts{i}"));
            let dir_s = dir.to_str().unwrap();
            let mut o = options(dir_s);
            o.planned = true;
            o.grid = 512;
            let (_, sum, _, states) =
                starts_request(o.clone(), &p, 1100, write);
            assert_eq!(states, 1);
            assert_eq!(sum, fresh(&p));
            let (from, sum, ok, _) =
                starts_request(o, &turn2, 1203, read);
            assert_eq!(from, want_from);
            assert!(ok);
            assert_eq!(sum, fresh(&turn2));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

}
