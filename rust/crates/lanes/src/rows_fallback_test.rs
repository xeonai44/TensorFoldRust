//! A multi-turn chain's disk states, with its longest files damaged after
//! catalog opening.
//!
//! Port of `zig/src/core/rows_fallback_test.zig` (209 lines).

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::rc::Rc;

    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_io::now_ns;
    use crate::rows_store::{self, Options, Rows};
    use tensorfold_core::prompt_cache_note::{Heard, SINK};

    fn rules() -> Rules {
        Rules {
            min_prompt: 0,
            min_gap: 1,
            lookahead: 1,
            ..Rules::default()
        }
    }

    fn options(root: &str) -> Options {
        Options {
            sync_writes: true,
            root: root.to_string(),
            identity: 322,
            cap: 1 << 26,
            floor: 0,
            daily: 1 << 28,
            lookahead: 1,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-rows-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    fn open_store(root: &str, f: &Fake) -> Store<Fake> {
        let mut store = Store::new(f.clone(), rules(), 1 << 30);
        rows_store::attach(&mut store, options(root)).unwrap();
        store
    }

    /// Seed four states at 1000..4000 under `root` through the sync writer.
    ///
    /// Upstream: `rows_fallback_test.zig:18  fn seed`.
    fn seed(root: &str, prompt: &[u32]) {
        let f = Fake::default();
        f.with(|x| x.prompt = prompt.to_vec());
        let mut store = open_store(root, &f);
        for at in [1000u32, 2000, 3000, 4000] {
            f.with(|x| x.at = at);
            assert!(store.keep(prompt, at, std::ptr::null_mut(), &[], &[]));
            let left = store.rows_drain(now_ns() + 3_000_000_000);
            assert_eq!(0, left);
        }
        assert_eq!(4, store.disk.as_ref().unwrap().states.len());
    }

    /// Flip a state file's first payload byte.
    ///
    /// Upstream: `rows_fallback_test.zig:33  fn damage`.
    fn damage(store: &Store<Fake>, at: u32) {
        let r = store.disk.as_ref().unwrap();
        let st = r
            .states
            .iter()
            .find(|s| s.at == at)
            .expect("the damaged state");
        let stem = std::str::from_utf8(&tensorfold_core::rows_chain::hex(&st.name))
            .unwrap()
            .to_string();
        let path = tensorfold_core::rows_file::path(&r.dir, &stem, ".st", false);
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let mut byte = [0u8; 1];
        file.seek(SeekFrom::Start(0)).unwrap();
        file.read_exact(&mut byte).unwrap();
        byte[0] ^= 128;
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&byte).unwrap();
    }

    fn begin_request(f: &Fake, store: &mut Store<Fake>, prompt: &[u32], history: u32) -> (u32, u64) {
        let plan = store.begin(prompt, history, &[], &[], std::ptr::null_mut(), &[]);
        let mut fam = f.clone();
        let sum = fam.pass(store, &plan);
        (plan.from, sum)
    }

    /// Mirrors `rows_fallback_test.zig:52`.
    #[test]
    fn one_shorter_disk_read_then_zero_even_when_a_third_state_remains() {
        for bad in 0..3usize {
            let dir = root(&format!("fallback-shorter-{bad}"));
            let prompt: Vec<u32> = (0..5000).map(|i| 17 + i % 997).collect();
            seed(&dir, &prompt);
            let f = Fake::default();
            f.with(|x| x.prompt = prompt.clone());
            let mut store = open_store(&dir, &f);
            let eligible = {
                let r = store.disk.as_ref().unwrap();
                r.states
                    .iter()
                    .filter(|s| r.matches(s, &prompt, &[], &[]))
                    .count()
            };
            for i in 0..bad {
                damage(&store, 4000 - 1000 * i as u32);
            }
            let (from, sum) = begin_request(&f, &mut store, &prompt, 4500);
            assert_eq!(fresh(&prompt), sum);
            assert_eq!(4, eligible);
            let want = if bad == 0 {
                4000
            } else if bad == 1 {
                3000
            } else {
                0
            };
            assert_eq!(want, from);
            let r = store.disk.as_ref().unwrap();
            assert_eq!(u64::from(bad < 2), r.counts.reads);
            assert_eq!(bad as u64, r.counts.failed);
            assert!(f.0.borrow().restored_ok);
            for e in &store.entries {
                assert_eq!(0, e.borrowers);
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors `rows_fallback_test.zig:68`.
    #[test]
    fn a_size_refusal_tries_only_the_next_position_with_files_retained() {
        let prompt: Vec<u32> = (0..5000).map(|i| 23 + i % 991).collect();
        for both in [false, true] {
            let dir = root(&format!("fallback-size-{both}"));
            seed(&dir, &prompt);
            let f = Fake::default();
            f.with(|x| {
                x.prompt = prompt.clone();
                x.blank_limit = Some(if both { 3000 } else { 4000 });
            });
            let mut store = open_store(&dir, &f);
            let plan = store.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(if both { 0 } else { 3000 }, plan.from);
            assert_eq!(
                &[4000u32, 3000][..],
                f.0.borrow().blank_calls.as_slice()
            );
            let mut fam = f.clone();
            let sum = fam.pass(&mut store, &plan);
            assert_eq!(fresh(&prompt), sum);
            let r = store.disk.as_ref().unwrap();
            assert_eq!(4, r.states.len());
            assert_eq!(0, r.counts.failed);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors `rows_fallback_test.zig:101`.
    #[test]
    fn the_next_compatible_position_wins_over_a_cheaper_shorter_read() {
        let dir = root("fallback-wins");
        let prompt = vec![11u32; 5000];
        seed(&dir, &prompt);
        let f = Fake::default();
        f.with(|x| x.prompt = prompt.clone());
        let mut store = open_store(&dir, &f);
        {
            let r = store.disk.as_mut().unwrap();
            r.prefill_rate = 1000.0;
            r.read_rate = 1e9;
            for state in &mut r.states {
                if state.at == 3000 {
                    state.own = 8_000_000_000;
                }
            }
        }
        let choice = crate::rows_select::shorter(&mut store, &prompt, &[], &[], None, 4000);
        let restore = choice.restore.expect("a shorter state");
        assert_eq!(
            3000,
            store.disk.as_ref().unwrap().states[restore].at
        );
        let mut changed = prompt.clone();
        changed[0] = 12;
        assert!(
            crate::rows_select::shorter(&mut store, &changed, &[], &[], None, 4000)
                .restore
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_fallback_test.zig:117`.
    #[test]
    fn two_failed_disk_reads_leave_the_lookup_the_shorter_state_kept_in_ram() {
        let dir = root("fallback-ram");
        let prompt: Vec<u32> = (0..5000).map(|i| 31 + i % 983).collect();
        seed(&dir, &prompt);
        let f = Fake::default();
        f.with(|x| {
            x.prompt = prompt.clone();
            x.at = 500;
        });
        let mut store = Store::new(f.clone(), rules(), 1 << 30);
        assert!(store.keep(&prompt, 500, std::ptr::null_mut(), &[], &[]));
        rows_store::attach(&mut store, options(&dir)).unwrap();
        damage(&store, 4000);
        damage(&store, 3000);
        let heard = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        let plan = store.begin(&prompt, 4500, &[], &[], std::ptr::null_mut(), &[]);
        let mut fam = f.clone();
        let sum = fam.pass(&mut store, &plan);
        SINK.with(|s| *s.borrow_mut() = None);
        let text = heard.borrow().text().to_string();
        assert_eq!(500, plan.from);
        let r = store.disk.as_ref().unwrap();
        assert_eq!(2, r.counts.failed);
        assert_eq!(0, r.counts.reads);
        assert!(text.contains("disk restore of 3000 tokens failed ("), "{text}");
        assert!(
            text.ends_with("); resuming the shorter state kept in RAM\n"),
            "{text}"
        );
        assert_eq!(fresh(&prompt), sum);
        assert!(f.0.borrow().restored_ok);
        for e in &store.entries {
            assert_eq!(0, e.borrowers);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_fallback_test.zig:144`.
    #[test]
    fn two_state_files_gone_under_a_tight_budget_leave_the_shorter_state_in_ram() {
        let dir = root("fallback-gone");
        let prompt: Vec<u32> = (0..5000).map(|i| 37 + i % 977).collect();
        let other = vec![5u32; 3000];
        seed(&dir, &prompt);
        let f = Fake::default();
        let mut rf = Fake::default();
        let disk = Rows::open(&mut rf, options(&dir)).unwrap();
        f.with(|x| {
            x.prompt = other.clone();
            x.at = 2000;
        });
        let mut store = Store::new(f.clone(), rules(), 1 << 30);
        assert!(store.keep(&other, 2000, std::ptr::null_mut(), &[], &[]));
        f.with(|x| {
            x.prompt = prompt.clone();
            x.at = 500;
        });
        assert!(store.keep(&prompt, 500, std::ptr::null_mut(), &[], &[]));
        let blank = disk.blank_bytes(&mut rf, 3000);
        store.budget = store.held + blank - 1;
        store.disk = Some(disk);
        let names: Vec<_> = store
            .disk
            .as_ref()
            .unwrap()
            .states
            .iter()
            .filter(|st| st.at >= 3000)
            .map(|st| st.name)
            .collect();
        {
            let r = store.disk.as_ref().unwrap();
            for n in names {
                rows_store::unlink_name(&r.dir, &n, ".st");
            }
        }
        let heard = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        let plan = store.begin(&prompt, 4500, &[], &[], std::ptr::null_mut(), &[]);
        let mut fam = f.clone();
        let sum = fam.pass(&mut store, &plan);
        SINK.with(|s| *s.borrow_mut() = None);
        let text = heard.borrow().text().to_string();
        assert_eq!(500, plan.from);
        assert_eq!(0, f.0.borrow().blanks);
        let r = store.disk.as_ref().unwrap();
        assert_eq!(2, r.counts.failed);
        assert_eq!(0, r.counts.reads);
        assert_eq!(2, r.states.len());
        assert!(text.contains("a disk state failed its check"), "{text}");
        assert!(text.contains("disk restore of 4000 tokens failed ("), "{text}");
        assert!(text.contains("disk restore of 3000 tokens failed ("), "{text}");
        assert!(
            text.ends_with("); resuming the shorter state kept in RAM\n"),
            "{text}"
        );
        assert_eq!(fresh(&prompt), sum);
        assert!(f.0.borrow().restored_ok);
        for e in &store.entries {
            assert_eq!(0, e.borrowers);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
