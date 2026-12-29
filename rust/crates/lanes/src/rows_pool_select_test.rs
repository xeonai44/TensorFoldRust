//! A pooled restore admits only reclaimable storage and keeps the borrowed
//! RAM fallback alive.
//!
//! Port of `zig/src/core/rows_pool_select_test.zig` (200 lines).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Plan, Rules, Snapshots, Store};
    use crate::prompt_cache_fake::Fake;
    use crate::rows_fake::fresh;
    use crate::rows_io::now_ns;
    use crate::rows_read::{self, ResumeFrom};
    use crate::rows_store::{Options, Rows, Spill};

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_gap: 1,
            min_prompt: 0,
            ..Rules::default()
        }
    }

    fn options(root: &str) -> Options {
        Options {
            sync_writes: true,
            root: root.to_string(),
            identity: 1691,
            cap: 1 << 20,
            floor: 0,
            daily: 1 << 20,
            lookahead: 1,
            spill: Spill::Off,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-pool-select-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    fn prompt() -> Vec<u32> {
        (0..64).map(|i| 100 + i).collect()
    }

    /// A state kept at 20 tokens, written to disk under `dir`.
    fn seed(dir: &str, prompt: &[u32]) {
        let f = Fake::default();
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 20;
            inner.sum = fresh(&prompt[..20]);
            inner.pooled = true;
        }
        let mut fam = f.clone();
        let r = Rows::open(&mut fam, options(dir)).unwrap();
        let mut s = Store::new(f.clone(), rules(), 1000);
        s.disk = Some(r);
        assert!(s.keep(prompt, 20, std::ptr::null_mut(), &[], &[]));
        let left = s.rows_drain(now_ns() + 3_000_000_000);
        assert_eq!(0, left);
        assert_eq!(s.disk.as_ref().unwrap().states.len(), 1);
    }

    /// Mirrors `rows_pool_select_test.zig:35`.
    #[test]
    fn pooled_buffers_trim_only_when_supported_and_never_steal_a_borrowed_state() {
        for can_trim in [false, true] {
            let dir = root(&format!("trim-{can_trim}"));
            let mut prompt = prompt();
            seed(&dir, &prompt);

            let mut f = Fake::default();
            {
                let mut inner = f.0.borrow_mut();
                inner.at = 5;
                inner.sum = fresh(&prompt[..5]);
                inner.pooled = true;
                inner.trim_removed = !can_trim;
                inner.fresh_blank = false;
            }
            let mut fam_disk = f.clone();
            let disk = Rows::open(&mut fam_disk, options(&dir)).unwrap();
            let mut store = Store::new(f.clone(), rules(), 240);
            assert!(store.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
            let borrowed = store.entries[0].id;
            store.entries[0].borrowers = 1;
            prompt[0] = 999;
            {
                let mut inner = f.0.borrow_mut();
                inner.at = 7;
                inner.sum = fresh(&prompt[..7]);
            }
            assert!(store.keep(&prompt, 7, std::ptr::null_mut(), &[], &[]));
            prompt[0] = 100;
            store.disk = Some(disk);

            let status = rows_read::resumable(&mut store, &prompt, &[], &[]);
            assert_eq!(status.from == ResumeFrom::Disk, can_trim);
            let restored = rows_read::recall(&mut store, &prompt, 64, &[], &[], Some(borrowed))
                .expect("a restore or the borrowed RAM state");
            let restored_at = store.entry(restored).at;
            assert_eq!(restored_at, if can_trim { 20 } else { 5 });
            assert_eq!(
                store.disk.as_ref().unwrap().counts.reads,
                u64::from(can_trim)
            );
            assert_eq!(store.counts.evicted, u64::from(can_trim));
            assert_eq!(store.entry(borrowed).borrowers, 1);
            let held = store.held();
            let spare = store.spare();
            assert!(held + spare <= store.budget());

            let saved = &store.entry(restored).saved;
            Snapshots::restore(&mut f, std::ptr::null_mut(), saved).unwrap();
            let plan = Plan { from: restored_at, marks: Vec::new(), why: Default::default(), miss: None };
            assert_eq!(f.pass(&mut store, &prompt, &plan), fresh(&prompt));
            store.release(borrowed);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors `rows_pool_select_test.zig:90`.
    #[test]
    fn a_pool_without_trim_reads_into_the_spare_storage_an_eviction_leaves_as_a_keep_would() {
        let dir = root("no-trim");
        let mut prompt = prompt();
        seed(&dir, &prompt);

        let mut f = Fake::default();
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 5;
            inner.sum = fresh(&prompt[..5]);
            inner.pooled = true;
            inner.trim_removed = true;
            inner.fresh_blank = false;
        }
        let mut fam_disk = f.clone();
        let disk = Rows::open(&mut fam_disk, options(&dir)).unwrap();
        let mut store = Store::new(f.clone(), rules(), 240);
        assert!(store.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
        let borrowed = store.entries[0].id;
        store.entries[0].borrowers = 1;
        prompt[0] = 999;
        // another conversation's state: its storage, once evicted, can take
        // the read (120 >= 110)
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 30;
            inner.sum = fresh(&prompt[..30]);
        }
        assert!(store.keep(&prompt, 30, std::ptr::null_mut(), &[], &[]));
        prompt[0] = 100;
        store.disk = Some(disk);

        assert_eq!(
            rows_read::resumable(&mut store, &prompt, &[], &[]).from,
            ResumeFrom::Disk
        );
        let restored = rows_read::recall(&mut store, &prompt, 64, &[], &[], Some(borrowed))
            .expect("a restore or the borrowed RAM state");
        let restored_at = store.entry(restored).at;
        assert_eq!(restored_at, 20);
        assert_eq!(store.disk.as_ref().unwrap().counts.reads, 1);
        assert_eq!(store.counts.evicted, 1);
        let held = store.held();
        let spare = store.spare();
        assert!(held + spare <= store.budget());

        let saved = &store.entry(restored).saved;
        Snapshots::restore(&mut f, std::ptr::null_mut(), saved).unwrap();
        let plan = Plan { from: restored_at, marks: Vec::new(), why: Default::default(), miss: None };
        assert_eq!(f.pass(&mut store, &prompt, &plan), fresh(&prompt));
        store.release(borrowed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_pool_select_test.zig:152`.
    #[test]
    fn a_pool_that_also_trims_reads_a_disk_state_only_within_its_budget_whatever_it_reuses() {
        let dir = root("trim-reuse");
        let mut prompt = prompt();
        seed(&dir, &prompt);

        let mut f = Fake::default();
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 5;
            inner.sum = fresh(&prompt[..5]);
            inner.pooled = true;
            inner.trim_removed = false;
            inner.fresh_blank = true;
        }
        // upstream's `table.rows = &Fresh.api` over the pooled vtable
        assert!(f.has_reuses() && f.has_trim());
        let mut fam_disk = f.clone();
        let disk = Rows::open(&mut fam_disk, options(&dir)).unwrap();
        let mut store = Store::new(f.clone(), rules(), 240);
        assert!(store.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
        let borrowed = store.entries[0].id;
        store.entries[0].borrowers = 1;
        prompt[0] = 999;
        // another conversation's state: once evicted, its spare storage is
        // one the family says takes the read
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 30;
            inner.sum = fresh(&prompt[..30]);
        }
        assert!(store.keep(&prompt, 30, std::ptr::null_mut(), &[], &[]));
        prompt[0] = 100;
        store.disk = Some(disk);

        assert_eq!(
            rows_read::resumable(&mut store, &prompt, &[], &[]).from,
            ResumeFrom::Disk
        );
        let restored = rows_read::recall(&mut store, &prompt, 64, &[], &[], Some(borrowed))
            .expect("a restore or the borrowed RAM state");
        let restored_at = store.entry(restored).at;
        assert_eq!(restored_at, 20);
        assert_eq!(store.disk.as_ref().unwrap().counts.reads, 1);
        assert_eq!(store.counts.evicted, 1);
        let held = store.held();
        let spare = store.spare();
        // the spare storage was trimmed for the new storage, not left over it
        assert!(held + spare <= store.budget());

        let saved = &store.entry(restored).saved;
        Snapshots::restore(&mut f, std::ptr::null_mut(), saved).unwrap();
        let plan = Plan { from: restored_at, marks: Vec::new(), why: Default::default(), miss: None };
        assert_eq!(f.pass(&mut store, &prompt, &plan), fresh(&prompt));
        store.release(borrowed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
