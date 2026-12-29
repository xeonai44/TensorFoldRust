//! Restoration borrowers survive invalidation; collection and budget
//! eviction cannot free their state early.
//!
//! Port of `zig/src/core/prompt_cache_lifetime_test.zig` (all seven walks).
//! The port keeps lookups by entry id and saves as owned boxes, so the walks
//! capture the saved state's opaque pointer for `expired_ptr`/`borrowed_ptr`
//! and use the safe `RestoreSink` callback object for the restore log.

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use crate::prompt_cache::{
        RestoreDetails, RestoreSink, Rules, Snapshots, Store, StoreError,
    };
    use crate::prompt_cache_fake::{fresh, Fake};
    use crate::rows_async_fixture as fixture;
    use crate::rows_store::Spill;

    fn saved_ptr<F: Snapshots>(s: &Store<F>, id: u64) -> usize {
        F::saved_ptr(&s.entry(id).saved) as usize
    }

    #[derive(Default)]
    struct LogState {
        calls: usize,
        legacy: usize,
        last: Option<RestoreDetails>,
    }

    #[derive(Clone)]
    struct Log(Arc<Mutex<LogState>>);

    impl Default for Log {
        fn default() -> Log {
            Log(Arc::new(Mutex::new(LogState::default())))
        }
    }

    impl RestoreSink for Log {
        fn write(&mut self, _kept: u32, _err: &StoreError) {
            self.0.lock().unwrap().legacy += 1;
        }
        fn details(&mut self, report: &RestoreDetails) {
            let mut l = self.0.lock().unwrap();
            l.calls += 1;
            l.last = Some(report.clone());
        }
    }

    /// Mirrors `prompt_cache_lifetime_test.zig:9`.
    #[test]
    fn an_expired_restore_stays_alive_until_its_final_borrower_reports_failure() {
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut f = Fake::default();
        let mut s = Store::new(f.clone(), Rules { min_prompt: 0, ..Rules::default() }, 1000);
        let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        let _ = f.pass(&mut s, &prompt, &p);
        let one = s
            .lookup(&prompt, 4, &[], &[], &[])
            .entry
            .expect("the kept state");
        let two = s
            .lookup(&prompt, 4, &[], &[], &[])
            .entry
            .expect("the kept state");
        let saved = saved_ptr(&s, one);
        let held = s.held();
        assert!(s.borrowed_ptr(saved));
        s.expired_ptr(saved);
        s.expired_ptr(saved);
        s.collect_expired();
        assert!(s.find(&prompt, &[], &[]).is_none());
        assert_eq!(4, s.entry(one).at);
        assert_eq!(1, f.0.borrow().live);
        assert_eq!(held, s.held());
        assert!(!s.borrowed_ptr(saved), "an expired state is not borrowed");
        s.release(one); // cancellation of one borrower leaves the other's entry and saved state
        assert_eq!(1, f.0.borrow().live);
        assert!(!s.borrowed_ptr(saved), "expired states are excluded even while borrowed");
        s.resumed(two, &prompt, false);
        assert_eq!(0, f.0.borrow().live);
        assert_eq!(0, s.held());
        assert_eq!(1, s.counts.evicted);
        assert_eq!(1, s.counts.failed);
        assert!(!s.borrowed_ptr(saved));
        let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
    }

    /// Mirrors `prompt_cache_lifetime_test.zig:33`.
    #[test]
    fn invalidating_the_longest_prefix_leaves_a_valid_shorter_prefix_usable() {
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut f = Fake::default();
        let mut s = Store::new(f.clone(), Rules { min_prompt: 0, ..Rules::default() }, 1000);
        let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        let _ = f.pass(&mut s, &prompt, &p);
        let p = s.begin(&prompt, 8, &[], &[], std::ptr::null_mut(), &[]);
        let _ = f.pass(&mut s, &prompt, &p);
        let longest = s.find(&prompt, &[], &[]).expect("the state at 8");
        assert_eq!(8, s.entry(longest).at);
        let saved = saved_ptr(&s, longest);
        s.expired_ptr(saved);
        let shorter = s.find(&prompt, &[], &[]).expect("the state at 4");
        assert_eq!(4, s.entry(shorter).at);
        let plan = s.begin(&prompt, 8, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(4, plan.from);
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &plan));
    }

    /// Mirrors `prompt_cache_lifetime_test.zig:48`.
    #[test]
    fn clear_and_forget_invalidate_borrowed_entries_without_freeing_them() {
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut f = Fake::default();
        let mut s = Store::new(f.clone(), Rules { min_prompt: 0, ..Rules::default() }, 1000);
        let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        let _ = f.pass(&mut s, &prompt, &p);
        let entry = s
            .lookup(&prompt, 4, &[], &[], &[])
            .entry
            .expect("the kept state");
        s.forget(&prompt, 4, &[]);
        s.clear();
        assert!(s.find(&prompt, &[], &[]).is_none());
        assert_eq!(1, f.0.borrow().live);
        s.release(entry);
        assert_eq!(0, f.0.borrow().live);
        assert_eq!(0, s.held());
    }

    /// Mirrors `prompt_cache_lifetime_test.zig:61`.
    #[test]
    fn budget_pressure_refuses_a_keep_rather_than_evicting_an_outstanding_lookup() {
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut f = Fake::default();
        let mut s = Store::new(f.clone(), Rules { min_prompt: 0, ..Rules::default() }, 104);
        let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        let _ = f.pass(&mut s, &prompt, &p);
        let entry = s
            .lookup(&prompt, 4, &[], &[], &[])
            .entry
            .expect("the kept state");
        let other = [99u32, 98, 97, 96, 95];
        assert!(!s.keep(&other, 4, std::ptr::null_mut(), &[], &[]));
        assert_eq!(4, s.entry(entry).at);
        assert_eq!(1, f.0.borrow().live);
        s.release(entry);
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 4;
            inner.sum = fresh(&other[..4]);
        }
        assert!(s.keep(&other, 4, std::ptr::null_mut(), &[], &[]));
    }

    /// Mirrors `prompt_cache_lifetime_test.zig:75`.
    #[test]
    fn glm_expiry_a_failed_restore_reports_whether_the_state_was_already_expired_on_arrival() {
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut f = Fake::default();
        let mut s = Store::new(f.clone(), Rules { min_prompt: 0, ..Rules::default() }, 1000);
        let log = Log::default();
        s.restore_log = Some(Box::new(log.clone()));
        for (i, expired_before) in [false, true].into_iter().enumerate() {
            let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
            let _ = f.pass(&mut s, &prompt, &p);
            let entry = s
                .lookup(&prompt, 4, &[], &[], &[])
                .entry
                .expect("the kept state");
            let saved = saved_ptr(&s, entry);
            if expired_before {
                s.expired_ptr(saved);
            }
            s.resumed_with_reason(entry, &prompt, Some(StoreError::SnapshotStale));
            // The final release can destroy the entry; inspect the captured report and store instead.
            let (calls, legacy, last) = {
                let state = log.0.lock().unwrap();
                (state.calls, state.legacy, state.last.clone())
            };
            assert_eq!(i + 1, calls);
            assert_eq!(0, legacy);
            assert_eq!(i as u64 + 1, s.counts.failed);
            let last = last.expect("the captured details");
            assert_eq!(expired_before, last.expired);
            assert_eq!(4, last.kept);
            assert_eq!(prompt.len(), last.prompt);
            assert_eq!(StoreError::SnapshotStale, last.err);
            assert!(!s.borrowed_ptr(saved));
        }
        assert_eq!(0, log.0.lock().unwrap().legacy);
    }

    /// Mirrors `prompt_cache_lifetime_test.zig:124`.
    #[test]
    fn glm_expiry_actual_store_borrow_query_lasts_until_the_last_release_and_excludes_expired() {
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut f = Fake::default();
        let mut s = Store::new(f.clone(), Rules { min_prompt: 0, ..Rules::default() }, 1000);
        let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        let _ = f.pass(&mut s, &prompt, &p);
        let first = s
            .lookup(&prompt, 4, &[], &[], &[])
            .entry
            .expect("the kept state");
        let second = s
            .lookup(&prompt, 4, &[], &[], &[])
            .entry
            .expect("the kept state");
        let saved = saved_ptr(&s, first);
        assert_eq!(first, second);
        assert!(s.borrowed_id(first));
        assert!(s.borrowed_ptr(saved));
        s.release(first);
        assert!(s.borrowed_ptr(saved));
        s.expired_ptr(saved);
        assert!(!s.borrowed_ptr(saved));
        assert!(!s.borrowed_id(second));
        s.collect_expired();
        assert_eq!(1, s.entry(second).borrowers);
        s.release(second);
        assert!(!s.borrowed_ptr(saved));
        assert!(s.entries().is_empty());
    }

    /// Mirrors `prompt_cache_lifetime_test.zig:142`.
    #[test]
    fn an_expired_state_reaches_the_eviction_only_disk_store_before_ram_releases_it() {
        let mut x =
            fixture::Fixture::open("expired-spill", Spill::Evicted, true, 1 << 30).unwrap();
        let p = fixture::prompt(71);
        x.keep(&p, 1000);
        let (starts, spans) = {
            let f = x.family.0.borrow();
            (f.starts.clone(), f.spans.clone())
        };
        let entry = x
            .store
            .lookup(&p, 0, &[], &starts, &spans)
            .entry
            .expect("the kept state");
        let saved = <crate::rows_fake::Fake as Snapshots>::saved_ptr(
            &x.store.entry(entry).saved,
        ) as usize;
        x.store.expired_ptr(saved);
        x.store.release(entry);
        assert_eq!(0, x.store.entries().len());
        assert_eq!(1, x.rows().states.len());
        x.close();
    }

    /// Port-added: a scoped restore's refusal keeps the backend's reason
    /// through `scoped_resumed_with_reason` (upstream `lane_job.zig:122`'s
    /// `resumedWithReason`), not the shared `resumed` fallback.
    #[test]
    fn a_scoped_restore_failure_reports_the_reason_through_the_scoped_resume_seam() {
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules {
                min_prompt: 0,
                ..Rules::default()
            },
            1000,
        );
        let mut scoped = std::mem::take(&mut s.scoped);
        let idx = scoped.open(&mut s, 7).expect("scope open");
        let log = Log::default();
        scoped.slots[idx].store.restore_log = Some(Box::new(log.clone()));
        s.scoped = scoped;
        let plan = s.scoped.slots[idx]
            .store
            .begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        let mut f = f;
        let _ = f.pass(&mut s.scoped.slots[idx].store, &prompt, &plan);
        let id = {
            let slot = &mut s.scoped.slots[idx];
            slot.store
                .lookup(&prompt, 4, &[], &[], &[])
                .entry
                .expect("the kept state")
        };
        s.scoped_resumed_with_reason(idx, id, &prompt, Some(StoreError::SnapshotStale));
        let state = log.0.lock().unwrap();
        assert_eq!(1, state.calls);
        assert_eq!(0, state.legacy);
        let last = state.last.clone().expect("the captured details");
        assert_eq!(StoreError::SnapshotStale, last.err);
        assert_eq!(4, last.kept);
        assert_eq!(prompt.len(), last.prompt);
        drop(state);
        let g = &s.scoped.slots[idx].store;
        assert_eq!(1, g.counts.failed);
        assert_eq!(0, f.0.borrow().live);
    }

}
