//! Gated cancellation and codec rollback on the real page tier, tree and worker.
//!
//! Port of `zig/src/core/page_disk_faults_test.zig` (130 lines): all three
//! walks over the ported `Tier`, `RadixTree`, `Worker` and fixture `Rig`.

#[cfg(test)]
pub(crate) mod tests {
    use crate::page_disk_worker::{Job, ReadGate};
    use crate::prompt_page_disk::Error;
    use crate::prompt_page_disk_test::tests::{identity_base, tmp_root, Rig, State};
    use crate::prompt_radix_tree::RadixTree;
    use crate::rows_io as clock;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tensorfold_core::prompt_radix::Query;

    const PROMPT_A: [u32; 17] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

    /// Mirrors `page_disk_faults_test.zig:8 wait`.
    fn wait(flag: &AtomicBool) -> Result<(), Error> {
        let until = clock::now_ns() + 5 * 1_000_000_000;
        while !flag.load(Ordering::Acquire) {
            if clock::now_ns() > until {
                return Err(Error::DiskTimeout);
            }
            clock::nap();
        }
        Ok(())
    }

    /// Mirrors upstream's `defer gate.proceed.store(true, .release)`.
    struct Proceed(Arc<ReadGate>);

    impl Drop for Proceed {
        fn drop(&mut self) {
            self.0.proceed.store(true, Ordering::Release);
        }
    }

    /// Mirrors `page_disk_faults_test.zig:15 unnamed`.
    fn unnamed(_: [u8; 32]) -> bool {
        false
    }

    /// Mirrors `page_disk_faults_test.zig:18 named`.
    fn named(_: [u8; 32]) -> bool {
        true
    }

    /// Mirrors `page_disk_faults_test.zig:21`: gated cancellation retries an
    /// identical request before its first read completes.
    #[test]
    fn gated_cancellation_retries_an_identical_request_before_its_first_read_completes() {
        let root = tmp_root("faults-gated");
        let gate = Arc::new(ReadGate::default());
        let _proceed = Proceed(gate.clone());
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let q = Query::of(&PROMPT_A);
        r.keep(&q, 16);
        r.flush().unwrap();
        r.evict(&q).unwrap();
        let worker = r.tier.worker();
        worker.set_read_gate(Some(gate.clone()));
        r.tier.prefetch(&mut r.s, &q);
        wait(&gate.entered).unwrap();
        let request = r.tier.request_name(&r.s, &q);
        let first = worker.read_job(request).expect("first read job");
        r.tier.sweep(&unnamed);
        r.tier.prefetch(&mut r.s, &q);
        let retry = worker.read_job(request).expect("retry read job");
        assert!(!Arc::ptr_eq(&first, &retry));
        assert!(!first.is_done());
        assert!(!retry.is_done());
        assert_eq!(r.fake.borrow().imports, 0);
        gate.proceed.store(true, Ordering::Release);
        wait(first.done_flag()).unwrap();
        wait(retry.done_flag()).unwrap();
        assert!(first.bundle.lock().unwrap().is_none());
        assert_eq!(first.charge(), 0);
        r.tier.sweep(&named);
        assert_eq!(worker.slot_count(), 1);
        let kept = worker.read_job(request).expect("retry kept");
        assert!(Arc::ptr_eq(&kept, &retry));
        let expected = r.fake.borrow().live;
        r.fake.borrow_mut().live = State::default();
        assert_eq!(r.begin(&q).unwrap(), 16);
        assert_eq!(r.fake.borrow().live, expected);
        r.evict(&q).unwrap();
        r.tier.sweep(&unnamed);
        assert_eq!(worker.read_used(), 0);
        assert_eq!(r.pool_available(), 64);
        assert_eq!(worker.slot_count(), 0);
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `page_disk_faults_test.zig:68`: a completed read without a
    /// bundle is a clean miss.
    #[test]
    fn a_completed_read_without_a_bundle_is_a_clean_miss() {
        let root = tmp_root("faults-miss");
        let gate = Arc::new(ReadGate::default());
        let _proceed = Proceed(gate.clone());
        let mut r = Rig::open(&root, identity_base()).unwrap();
        let worker = r.tier.worker();
        worker.set_read_gate(Some(gate.clone()));
        let q = Query::of(&PROMPT_A);
        let name = r.tier.request_name(&r.s, &q);
        let job = Arc::new(Job::new_read(name, Vec::new()));
        job.mark_done();
        job.set_taken(true);
        assert!(worker.submit(job.clone()));
        let mut probe_name = name;
        probe_name[0] ^= 1;
        let probe = Arc::new(Job::new_read(probe_name, Vec::new()));
        assert!(worker.submit(probe.clone()));
        wait(&gate.entered).unwrap();
        let probe_claimed = worker.taken_locked(&probe);
        // Drain a wrongly claimed fixture before reporting ownership, so
        // regressions never free live worker memory.
        if !probe_claimed {
            job.set_done(false);
        }
        gate.proceed.store(true, Ordering::Release);
        if !probe_claimed {
            wait(job.done_flag()).unwrap();
        }
        wait(probe.done_flag()).unwrap();
        worker.remove(&probe);
        assert_eq!(r.begin(&q).unwrap(), 0);
        assert!(worker.read_job(name).is_none());
        assert_eq!(r.tier.counts().no_page, 1);
        assert_eq!(worker.read_used(), 0);
        assert_eq!(r.pool_available(), 64);
        assert!(probe_claimed);
        r.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `page_disk_faults_test.zig:104`: codec faults after one page or
    /// a blank snapshot release holds without tree publication.
    #[test]
    fn codec_faults_after_one_page_or_a_blank_snapshot_release_holds_without_tree_publication() {
        for state_fault in [false, true] {
            let root = tmp_root(&format!("faults-codec-{state_fault}"));
            let mut r = Rig::open(&root, identity_base()).unwrap();
            let q = Query::of(&PROMPT_A);
            r.keep(&q, 16);
            r.flush().unwrap();
            r.evict(&q).unwrap();
            let drops = r.fake.borrow().drops;
            {
                let mut f = r.fake.borrow_mut();
                if state_fault {
                    f.fail_state = true;
                } else {
                    f.fail_page = Some(1);
                }
            }
            assert_eq!(r.begin(&q).unwrap(), 0);
            {
                let f = r.fake.borrow();
                assert_eq!(f.imports, if state_fault { 4 } else { 1 });
                assert_eq!(f.blanks, usize::from(state_fault));
                assert_eq!(f.drops, drops + usize::from(state_fault));
            }
            assert_eq!(r.pool_available(), 64);
            let snaps = r
                .s
                .tree
                .as_ref()
                .unwrap()
                .as_any()
                .downcast_ref::<RadixTree>()
                .unwrap()
                .tree
                .snaps;
            assert_eq!(snaps, 0);
            assert!(r.s.find_prompt(&q).is_none());
            let counts = r.tier.counts();
            assert_eq!(counts.restored, 0);
            assert_eq!(counts.io, 1);
            let worker = r.tier.worker();
            assert_eq!(worker.read_used(), 0);
            assert_eq!(worker.slot_count(), 0);
            r.close();
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
