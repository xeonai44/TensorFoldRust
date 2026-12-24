//! Persisted selections restore the exact host image and retain RAM on read
//! failure.
//!
//! Port of `zig/src/core/rows_recall_select_test.zig` (135 lines).

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};

    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_io::now_ns;
    use crate::rows_read::ResumeFrom;
    use crate::rows_store::{self, Options, Rows};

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
            identity: 169,
            cap: 1 << 26,
            floor: 0,
            daily: 1 << 28,
            lookahead: 1,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-recall-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    fn seed(root: &str, prompt: &[u32]) {
        let f = Fake::default();
        f.with(|x| x.prompt = prompt.to_vec());
        let mut store = Store::new(f.clone(), rules(), 1 << 30);
        rows_store::attach(&mut store, options(root)).unwrap();
        for at in [1400u32, 2600] {
            f.with(|x| x.at = at);
            assert!(store.keep(prompt, at, std::ptr::null_mut(), &[], &[]));
            let left = store.rows_drain(now_ns() + 3_000_000_000);
            assert_eq!(0, left);
        }
        assert_eq!(2, store.disk.as_ref().unwrap().states.len());
    }

    fn damage(r: &Rows, index: usize) {
        let stem = std::str::from_utf8(&tensorfold_core::rows_chain::hex(&r.states[index].name))
            .unwrap()
            .to_string();
        let path = tensorfold_core::rows_file::path(&r.dir, &stem, ".st", false);
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let mut b = [0u8; 1];
        file.seek(SeekFrom::Start(0)).unwrap();
        file.read_exact(&mut b).unwrap();
        b[0] ^= 128;
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&b).unwrap();
    }

    /// Mirrors `rows_recall_select_test.zig:33`.
    #[test]
    fn a_restart_under_a_reduced_budget_reads_the_smaller_state_and_equals_fresh() {
        for tight in [false, true] {
            let dir = root(&format!("tight-{tight}"));
            let prompt: Vec<u32> = (0..3000).map(|i| 17 + i * 3).collect();
            seed(&dir, &prompt);
            let f = Fake::default();
            f.with(|x| x.prompt = prompt.clone());
            let budget = if tight {
                Snapshots::bytes(&f, 1400)
            } else {
                1 << 30
            };
            let mut store = Store::new(f.clone(), rules(), budget);
            rows_store::attach(&mut store, options(&dir)).unwrap();
            let status = crate::rows_read::resumable(&mut store, &prompt, &[], &[]);
            let wanted: u32 = if tight { 1400 } else { 2600 };
            assert!(status.from == ResumeFrom::Disk && status.disk == wanted);
            let plan = store.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(wanted, plan.from);
            let mut fam = f.clone();
            let sum = fam.pass(&mut store, &plan);
            assert_eq!(fresh(&prompt), sum);
            assert!(f.0.borrow().restored_ok && store.held <= store.budget);
            assert_eq!(1, store.disk.as_ref().unwrap().counts.reads);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors `rows_recall_select_test.zig:51`.
    #[test]
    fn corrupt_files_and_allocation_refusal_keep_the_valid_ram_state() {
        for corrupt in [false, true] {
            let dir = root(&format!("keep-ram-{corrupt}"));
            let prompt: Vec<u32> = (0..3000).map(|i| 23 + i * 11).collect();
            seed(&dir, &prompt);
            let f = Fake::default();
            f.with(|x| {
                x.prompt = prompt.clone();
                x.at = 1400;
            });
            let mut rf = f.clone();
            let disk = Rows::open(&mut rf, options(&dir)).unwrap();
            let mut store = Store::new(f.clone(), rules(), 1 << 30);
            assert!(store.keep(&prompt, 1400, std::ptr::null_mut(), &[], &[]));
            if corrupt {
                let index = disk.best(&prompt, &[], &[], 0).expect("the longest state");
                damage(&disk, index);
            } else {
                f.with(|x| x.blank_limit = Some(0));
            }
            store.disk = Some(disk);
            assert!(
                crate::rows_read::resumable(&mut store, &prompt, &[], &[])
                    .from
                    == ResumeFrom::Disk
            );
            let plan = store.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(1400, plan.from);
            let mut fam = f.clone();
            let sum = fam.pass(&mut store, &plan);
            assert_eq!(fresh(&prompt), sum);
            assert!(f.0.borrow().restored_ok);
            let r = store.disk.as_ref().unwrap();
            assert_eq!(0, r.counts.reads);
            assert_eq!(u64::from(corrupt), r.counts.failed);
            assert_eq!(1, f.0.borrow().live);
            assert_eq!(0, store.entries[0].borrowers);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors `rows_recall_select_test.zig:92`.
    #[test]
    fn a_state_whose_directory_another_identitys_cap_removed_evicts_no_kept_state() {
        let dir = root("evicts");
        let prompt: Vec<u32> = (0..3000).map(|i| 29 + i * 7).collect();
        seed(&dir, &prompt);
        let kept: Vec<u32> = (0..1200).map(|i| 31 + i * 5).collect();
        let f = Fake::default();
        f.with(|x| {
            x.prompt = kept.clone();
            x.at = 1000;
        });
        let mut rf = f.clone();
        let disk = Rows::open(&mut rf, options(&dir)).unwrap();
        let budget = Snapshots::bytes(&f, 2600);
        let mut store = Store::new(f.clone(), rules(), budget);
        assert!(store.keep(&kept, 1000, std::ptr::null_mut(), &[], &[]));
        store.disk = Some(disk);
        f.with(|x| x.prompt = prompt.clone());
        let status = crate::rows_read::resumable(&mut store, &prompt, &[], &[]);
        assert!(status.from == ResumeFrom::Disk && status.disk == 2600);
        let mut o = options(&dir);
        o.identity = 170;
        o.reclaim_others = true;
        let mut of = f.clone();
        let mut other = Rows::open(&mut of, o.clone()).unwrap();
        let _ = other.room(&mut of, o.cap);
        assert!(
            crate::rows_read::recall(
                &mut store,
                &prompt,
                prompt.len() as u32,
                &[],
                &[],
                None
            )
            .is_none()
        );
        assert_eq!(0, store.counts.evicted);
        assert_eq!(1, store.entries.len());
        assert_eq!(1, f.0.borrow().live);
        assert_eq!(2, store.disk.as_ref().unwrap().counts.failed);
        drop(other);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
