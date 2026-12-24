//! --spill-gib's tests: states evicted from RAM written to the rows store,
//! read back equal, bounded, checked, cut off.
//!
//! Port of `zig/src/core/rows_spill_test.zig` (273 lines).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_io::now_ns;
    use crate::rows_slice::IDLE_SLICE_NS;
    use crate::rows_store::{self, Options, Spill};
    use tensorfold_core::rows_chain;
    use tensorfold_core::rows_file;

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-spill-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    fn options(dir: &str, spill: Spill) -> Options {
        Options {
            sync_writes: true,
            root: dir.to_string(),
            identity: 7,
            cap: 1 << 34,
            floor: 0,
            daily: 1 << 40,
            lookahead: 1,
            spill,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    /// A conversation's prompt: a head shared by every conversation `c`, then
    /// `n` tokens of its own.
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

    fn request(f: &Fake, s: &mut Store<Fake>, p: &[u32], history: u32) -> (u32, u64) {
        f.with(|x| x.prompt = p.to_vec());
        let (starts, spans) = {
            let x = f.0.borrow();
            (x.starts.clone(), x.spans.clone())
        };
        let plan = s.begin(p, history, &[], &starts, std::ptr::null_mut(), &spans);
        let mut fam = f.clone();
        let sum = fam.pass(s, &plan);
        (plan.from, sum)
    }

    fn one(f: &Fake, at: u32) -> u64 {
        Snapshots::bytes(f, at) + 1000
    }

    fn part_files(dir: &str) -> usize {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return 0;
        };
        rd.filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".part"))
            .count()
    }

    fn open(f: &Fake, budget: u64, o: Options) -> Store<Fake> {
        let mut store = Store::new(f.clone(), rules(), budget);
        rows_store::attach(&mut store, o).unwrap();
        store
    }

    /// Mirrors `rows_spill_test.zig:49`.
    #[test]
    fn a_state_evicted_from_ram_goes_to_disk_and_its_next_turn_resumes_from_it() {
        let dir = root("resume");
        let first = prompt(0, 1, 700);
        let mut again = first[..601].to_vec();
        again.extend_from_slice(&[1, 2]);
        {
            let f = Fake::default();
            let mut store = open(&f, one(&f, 600), options(&dir, Spill::Evicted));
            let _ = request(&f, &mut store, &first, 600);
            // nothing written behind
            assert!(!store.rows_pending() && !store.rows_step(IDLE_SLICE_NS));
            assert_eq!(0, store.disk.as_ref().unwrap().states.len());
            let _ = request(&f, &mut store, &prompt(0, 2, 700), 600); // first leaves RAM
            let r = store.disk.as_ref().unwrap();
            assert_eq!(1, r.states.len());
            assert_eq!(1, r.counts.writes);
            let got = request(&f, &mut store, &again, 602);
            assert_eq!(600, got.0);
            assert!(f.0.borrow().restored_ok);
            assert_eq!(fresh(&again), got.1);
            assert_eq!(1, store.disk.as_ref().unwrap().counts.reads);
        }
        let f = Fake::default(); // a restart reads the spilled state back too
        let mut store = open(&f, one(&f, 600), options(&dir, Spill::Evicted));
        let got = request(&f, &mut store, &again, 602);
        assert_eq!(600, got.0);
        assert!(f.0.borrow().restored_ok);
        assert_eq!(fresh(&again), got.1);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = now_ns();
    }

    /// Mirrors `rows_spill_test.zig:88`.
    #[test]
    fn checkpoint_slots_keeps_that_many_states_in_ram_and_the_oldest_goes_to_disk_first() {
        let dir = root("slots");
        let f = Fake::default();
        let mut o = options(&dir, Spill::Evicted);
        o.slots = Some(2);
        let mut store = open(&f, 1 << 30, o);
        assert_eq!(2, store.most);
        let talks: Vec<Vec<u32>> = (1..=3).map(|c| prompt(0, c, 700)).collect();
        for p in &talks {
            let _ = request(&f, &mut store, p, 600);
            assert!(store.entries.len() <= 2);
        }
        assert_eq!(1, store.disk.as_ref().unwrap().states.len());
        assert!(store.disk.as_ref().unwrap().best(&talks[0], &[], &[], 0).is_some());
        let mut again = talks[0][..601].to_vec();
        again.extend_from_slice(&[3, 4]);
        let got = request(&f, &mut store, &again, 602);
        assert_eq!(600, got.0);
        assert!(f.0.borrow().restored_ok);
        assert_eq!(fresh(&again), got.1);
        assert!(store.entries.len() <= 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_spill_test.zig:120`.
    #[test]
    fn past_the_spill_cap_the_oldest_spilled_state_goes_even_if_it_saves_more_tokens_a_byte() {
        let dir = root("cap");
        let f = Fake::default();
        let mut store = open(&f, one(&f, 2600), options(&dir, Spill::Evicted));
        let talks: Vec<(Vec<u32>, u32)> = vec![
            (prompt(2048, 1, 600), 2600),
            (prompt(2048, 2, 600), 2600),
            (prompt(0, 3, 1500), 1400),
            (prompt(0, 4, 1500), 1400),
            (prompt(0, 5, 1500), 1400),
        ];
        for (p, h) in &talks[..4] {
            let _ = request(&f, &mut store, p, *h);
        }
        assert_eq!(3, store.disk.as_ref().unwrap().states.len());
        let delta = {
            let r = store.disk.as_ref().unwrap();
            let idx = r.best(&talks[2].0, &[], &[], 0).unwrap();
            let third = &r.states[idx];
            r.held() + third.own + third.rows - 1
        };
        store.disk.as_mut().unwrap().cap = delta;
        let _ = request(&f, &mut store, &talks[4].0, talks[4].1);
        let r = store.disk.as_ref().unwrap();
        assert!(r.held() <= r.cap);
        assert!(r.best(&talks[0].0, &[], &[], 0).is_none()); // the oldest
        for (p, _) in &talks[1..4] {
            assert!(r.best(p, &[], &[], 0).is_some());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_spill_test.zig:151`.
    #[test]
    fn a_garbled_spilled_file_is_refused_forgotten_and_the_turn_prefills_again() {
        let dir = root("garbled");
        let f = Fake::default();
        let mut store = open(&f, one(&f, 600), options(&dir, Spill::Evicted));
        let first = prompt(0, 1, 700);
        let _ = request(&f, &mut store, &first, 600);
        let _ = request(&f, &mut store, &prompt(0, 2, 700), 600);
        assert_eq!(1, store.disk.as_ref().unwrap().states.len());
        let path = {
            let r = store.disk.as_ref().unwrap();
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
        let mut again = first[..601].to_vec();
        again.extend_from_slice(&[5, 6]);
        let got = request(&f, &mut store, &again, 602);
        assert_eq!(0, got.0);
        assert_eq!(fresh(&again), got.1);
        let r = store.disk.as_ref().unwrap();
        assert_eq!(1, r.counts.failed);
        assert!(r.best(&again, &[], &[], 0).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_spill_test.zig:183`.
    #[test]
    fn a_spill_cut_off_midway_leaves_no_state_a_later_turn_or_restart_reads() {
        let dir = root("cut");
        let first = prompt(0, 1, 700);
        let mut again = first[..601].to_vec();
        again.extend_from_slice(&[7, 8]);
        {
            let f = Fake::default(); // two blocks go out, then the copies fail
            f.with(|x| x.gathers = Some(2));
            let mut store = open(&f, one(&f, 600), options(&dir, Spill::Evicted));
            let _ = request(&f, &mut store, &first, 600);
            let _ = request(&f, &mut store, &prompt(0, 2, 700), 600);
            {
                let r = store.disk.as_ref().unwrap();
                assert_eq!(1, r.counts.failed);
                assert_eq!(0, r.states.len());
                assert_eq!(0, r.blocks.len()); // the blocks it wrote went with it
                assert_eq!(0, part_files(&r.dir));
            }
            f.with(|x| x.gathers = None);
            let got = request(&f, &mut store, &again, 602);
            assert_eq!(0, got.0);
            assert_eq!(fresh(&again), got.1);
            let r = store.disk.as_ref().unwrap();
            let stem = rows_chain::stem([9u8; 32]);
            let stray = rows_file::path(
                &r.dir,
                std::str::from_utf8(&rows_chain::hex(&stem)).unwrap(),
                ".st",
                true,
            );
            std::fs::write(&stray, b"").unwrap(); // as a server killed mid-write leaves it
        }
        let f = Fake::default();
        let mut store = open(&f, one(&f, 600), options(&dir, Spill::Evicted));
        assert_eq!(0, part_files(&store.disk.as_ref().unwrap().dir));
        let got = request(&f, &mut store, &again, 602);
        assert_eq!(0, got.0);
        assert_eq!(fresh(&again), got.1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_spill_test.zig:226`.
    #[test]
    fn with_learn_conversations_an_entry_evicted_before_its_write_is_finished_not_given_up() {
        let dir = root("finish");
        let f = Fake::default();
        let mut store = open(&f, one(&f, 600), options(&dir, Spill::Finish));
        let first = prompt(0, 5, 700);
        let _ = request(&f, &mut store, &first, 600);
        assert!(store.rows_pending()); // written behind, as --learn-conversations writes
        let _ = store.rows_step(IDLE_SLICE_NS);
        assert!(store.disk.as_ref().unwrap().job.is_some());
        let _ = request(&f, &mut store, &prompt(0, 6, 700), 600); // first leaves RAM mid-write
        assert_eq!(1, store.disk.as_ref().unwrap().states.len());
        assert!(store.disk.as_ref().unwrap().best(&first, &[], &[], 0).is_some());
        while store.rows_step(IDLE_SLICE_NS) {}
        assert_eq!(2, store.disk.as_ref().unwrap().states.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_spill_test.zig:251`.
    #[test]
    fn without_spill_nothing_changes_an_unwritten_evicted_state_is_dropped_and_the_ram_bound_is_the_familys() {
        let dir = root("off");
        let f = Fake::default();
        let mut store = open(&f, one(&f, 600), options(&dir, Spill::Off));
        assert_eq!(usize::MAX, store.most);
        let first = prompt(0, 1, 700);
        let _ = request(&f, &mut store, &first, 600);
        let _ = request(&f, &mut store, &prompt(0, 2, 700), 600); // evicted before any idle write
        assert_eq!(0, store.disk.as_ref().unwrap().states.len());
        assert!(store.rows_pending());
        while store.rows_step(IDLE_SLICE_NS) {}
        let r = store.disk.as_ref().unwrap();
        assert_eq!(1, r.states.len());
        assert!(r.best(&first, &[], &[], 0).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
