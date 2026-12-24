//! Cadence coalescing, turn deduplication, forks, in-flight cold-seed
//! recovery, and drain maximal tips.
//!
//! Port of `zig/src/core/rows_cadence_test.zig` (542 lines): all walks except
//! the async Gate-driven failed-seed walk, which needs in-process file-IO
//! fault injection omitted under ADR-077/ADR-085.

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::prompt_cache_miss::Reason;
    use crate::rows_cadence::Policy;
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_io::{nap, now_ns};
    use crate::rows_slice::IDLE_SLICE_NS;
    use crate::rows_store::{self, Options, Rows, Spill};
    use crate::rows_test_wait as waits;

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        }
    }

    fn policy(min_tokens: u32, min_new_tokens: u32, min_turns: u32) -> Policy {
        Policy {
            min_tokens,
            min_new_tokens,
            min_turns,
        }
    }

    struct Fixture {
        root: String,
        f: Fake,
        store: Store<Fake>,
    }

    impl Fixture {
        fn open(
            tag: &str,
            spill: Spill,
            sync: bool,
            policy: Policy,
            budget: u64,
            slots: Option<usize>,
        ) -> Fixture {
            let root = std::env::temp_dir().join(format!(
                "tf-cad-{tag}-{}",
                std::process::id()
            ));
            let root = root.to_string_lossy().into_owned();
            let _ = std::fs::remove_dir_all(&root);
            let f = Fake::default();
            let mut store = Store::new(f.clone(), rules(), budget);
            rows_store::attach(
                &mut store,
                Options {
                    root: root.clone(),
                    identity: 23,
                    cap: 1 << 30,
                    floor: 0,
                    daily: 1 << 30,
                    lookahead: 1,
                    spill,
                    sync_writes: sync,
                    staging_bytes: 2 << 20,
                    slots,
                    cadence: Some(policy),
                    ..Options::default()
                },
            )
            .unwrap();
            Fixture { root, f, store }
        }

        fn close(mut self) {
            self.store.clear();
            let _ = std::fs::remove_dir_all(&self.root);
        }

        fn keep(&mut self, tokens: &[u32], at: u32) {
            self.f.with(|x| {
                x.prompt = tokens.to_vec();
                x.at = at;
            });
            assert!(self.store.keep(
                tokens,
                at,
                std::ptr::null_mut(),
                &[],
                &[]
            ));
        }

        fn rows(&self) -> &Rows {
            self.store.disk.as_ref().expect("the rows tier")
        }

        fn rows_mut(&mut self) -> &mut Rows {
            self.store.disk.as_mut().expect("the rows tier")
        }

        fn drain_sync(&mut self) {
            while self.store.rows_step(IDLE_SLICE_NS) {}
        }

        fn settle_async(&mut self) {
            let end = waits::deadline();
            while self.store.rows_pending() {
                assert!(now_ns() < end, "WriterTimedOut");
                if self.store.rows_ready() {
                    let _ = self.store.rows_step(IDLE_SLICE_NS);
                } else {
                    nap();
                }
            }
            let Store {
                disk,
                family,
                entries,
                ..
            } = &mut self.store;
            if let Some(r) = disk.as_mut() {
                crate::rows_write::reap(r, family, entries);
            }
        }
    }

    fn build_branch(base: &[u32], tag: u32, total: usize) -> Vec<u32> {
        let mut out = vec![0u32; total];
        out[..base.len()].copy_from_slice(base);
        for (i, x) in out.iter_mut().enumerate().skip(base.len()) {
            *x = tag.wrapping_mul(100003).wrapping_add(i as u32);
        }
        out
    }

    /// Mirrors `rows_cadence_test.zig:80`.
    #[test]
    fn cold_seed_immediate_then_coalesce_until_min_new_tokens_or_min_turns_across_forking_chains() {
        let p = policy(500, 300, 3);
        let mut x = Fixture::open("fork-coalesce", Spill::Off, true, p, 1 << 30, None);
        let shared = build_branch(&[], 1, 505);
        let branch_a = build_branch(&shared, 2, 1100);
        let branch_b = build_branch(&shared, 3, 1100);
        // Turn 1: cold seed at 500 writes immediately.
        x.keep(&shared, 500);
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        // Branch A turn 2 (+80 tokens, 1 turn): deferred.
        x.keep(&branch_a, 580);
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        // Branch B turn 2 (+80 tokens, 1 turn): independent from A, deferred.
        x.keep(&branch_b, 580);
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        // Branch A turn 3 (+160 tokens, 2 turns): still deferred.
        x.keep(&branch_a, 660);
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        // Branch B turn 3 (+310 tokens >= min_new_tokens=300): triggers independently.
        x.keep(&branch_b, 810);
        x.drain_sync();
        assert_eq!(2, x.rows().counts.writes);
        assert_eq!(810, x.rows().states[1].at);
        // Branch A turn 4 (+240 < 300, 3 turns >= min_turns=3): triggers independently.
        x.keep(&branch_a, 740);
        x.drain_sync();
        assert_eq!(3, x.rows().counts.writes);
        assert_eq!(740, x.rows().states[2].at);
        // Branch A turn 5 (+50 tokens, 1 turn after 740): deferred again.
        x.keep(&branch_a, 790);
        x.drain_sync();
        assert_eq!(3, x.rows().counts.writes);
        x.close();
    }

    /// Mirrors `rows_cadence_test.zig:119`.
    #[test]
    fn multiple_marks_in_one_request_pass_count_as_one_turn_via_monotonic_generation() {
        let p = policy(300, 0, 2);
        let mut x = Fixture::open("multi-mark", Spill::Off, true, p, 1 << 30, None);
        let conv = build_branch(&[], 9, 1000);
        // Request 1 via begin(): marks 300 and 380 in the SAME request generation.
        {
            let prompt = &conv[..400];
            x.f.with(|f| f.prompt = prompt.to_vec());
            let plan = x
                .store
                .begin(prompt, 380, &[300], &[], std::ptr::null_mut(), &[]);
            assert_eq!(2, plan.marks.len());
            let mut fam = x.f.clone();
            let _ = fam.pass(&mut x.store, &plan);
            x.drain_sync();
            assert_eq!(1, x.rows().counts.writes);
            assert_eq!(300, x.rows().states[0].at);
        }
        // Request 2: multiple marks count as 1 turn (< min_turns=2).
        {
            let prompt = &conv[..540];
            x.f.with(|f| f.prompt = prompt.to_vec());
            let plan = x
                .store
                .begin(prompt, 520, &[450], &[], std::ptr::null_mut(), &[]);
            assert!(plan.marks.len() >= 2);
            let mut fam = x.f.clone();
            let _ = fam.pass(&mut x.store, &plan);
            x.drain_sync();
            assert_eq!(1, x.rows().counts.writes);
        }
        // Request 3: turn 2 writes its first mark once and defers later marks.
        {
            let prompt = &conv[..620];
            x.f.with(|f| f.prompt = prompt.to_vec());
            let plan = x
                .store
                .begin(prompt, 600, &[], &[], std::ptr::null_mut(), &[]);
            let first_mark = plan.marks[0];
            let mut fam = x.f.clone();
            let _ = fam.pass(&mut x.store, &plan);
            x.drain_sync();
            assert_eq!(2, x.rows().counts.writes);
            assert_eq!(first_mark, x.rows().states[1].at);
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            let best = x.rows().best(prompt, &[], &[], 0).unwrap();
            assert_eq!(600, x.rows().states[best].at);
        }
        x.close();
    }

    /// Mirrors `rows_cadence_test.zig:160`.
    #[test]
    fn tight_ram_eviction_of_intermediate_deferred_entries_preserves_turn_count() {
        let p = policy(300, 0, 3);
        let mut x = Fixture::open("tight-ram", Spill::Off, true, p, 1 << 30, Some(1));
        let conv = build_branch(&[], 11, 800);
        x.keep(&conv, 300);
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        x.keep(&conv, 340);
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        x.keep(&conv, 380);
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        x.keep(&conv, 420);
        x.drain_sync();
        assert_eq!(2, x.rows().counts.writes);
        assert_eq!(420, x.rows().states[1].at);
        x.close();
    }

    /// Mirrors `rows_cadence_test.zig:181`.
    #[test]
    fn queued_and_in_flight_cold_seed_detection_plus_failed_seed_recovery_in_sync_mode() {
        let p = policy(500, 300, 0);
        let mut x = Fixture::open("inflight-sync", Spill::Off, true, p, 1 << 30, None);
        let conv = build_branch(&[], 15, 1100);
        // Turn 1 cold-seeds into the queue (not yet started).
        x.keep(&conv, 520);
        assert_eq!(1, x.rows().queue.len());
        // Turn 2 sees queued 520 as base -> delta 60 < 300 -> deferred.
        x.keep(&conv, 580);
        assert_eq!(1, x.rows().queue.len());
        assert_eq!(1, x.rows().cadence.deferred.len());
        // Start Turn 1 (now in-flight); Turn 3 sees in-flight job -> deferred.
        assert!(x.store.rows_step(IDLE_SLICE_NS));
        assert!(x.rows().job.is_some());
        x.keep(&conv, 640);
        assert_eq!(0, x.rows().queue.len());
        assert_eq!(2, x.rows().cadence.deferred.len());
        // Force Turn 1's in-flight write to fail.
        x.f.with(|f| f.gathers = Some(0));
        x.drain_sync();
        assert_eq!(1, x.rows().counts.failed);
        assert_eq!(0, x.rows().states.len());
        assert!(x.rows().job.is_none());
        // Restore gathers and clear failure backoff: Turn 4 seeds fresh.
        x.f.with(|f| f.gathers = None);
        x.rows_mut().admission.set_retry_at(0);
        x.keep(&conv, 700);
        assert_eq!(1, x.rows().queue.len());
        x.drain_sync();
        assert_eq!(1, x.rows().counts.writes);
        assert_eq!(700, x.rows().states[0].at);
        x.close();
    }

    /// Mirrors `rows_cadence_test.zig:246`.
    #[test]
    fn drain_flushes_maximal_tips_preserving_equal_length_sibling_forks_in_both_modes() {
        for sync in [true, false] {
            let p = policy(500, 400, 0);
            let tag = if sync { "tips-sync" } else { "tips-async" };
            let mut x = Fixture::open(tag, Spill::Off, sync, p, 1 << 30, None);
            let root_p = build_branch(&[], 31, 520);
            let mid_p = build_branch(&root_p, 32, 610);
            let fork_a = build_branch(&mid_p, 33, 750);
            let fork_b = build_branch(&mid_p, 34, 750);
            // Cold seed root at 500.
            x.keep(&root_p, 500);
            if sync {
                x.drain_sync();
            } else {
                x.settle_async();
            }
            assert_eq!(1, x.rows().counts.writes);
            // Defer intermediate mid (600) and two equal-length sibling forks (700).
            x.keep(&mid_p, 600);
            x.keep(&fork_a, 700);
            x.keep(&fork_b, 700);
            assert_eq!(3, x.rows().cadence.deferred.len());
            // Clean drain flushes ONLY fork_a(700) and fork_b(700).
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(3, x.rows().counts.writes);
            assert_eq!(3, x.rows().states.len());
            let ia = x.rows().best(&fork_a, &[], &[], 0).unwrap();
            let ib = x.rows().best(&fork_b, &[], &[], 0).unwrap();
            assert_eq!(700, x.rows().states[ia].at);
            assert_eq!(700, x.rows().states[ib].at);
            // Verify bit-identical restore after reopening the store.
            let f2 = Fake::default();
            let mut s2 = Store::new(f2.clone(), rules(), 1 << 30);
            rows_store::attach(
                &mut s2,
                Options {
                    root: x.root.clone(),
                    identity: 23,
                    cap: 1 << 30,
                    floor: 0,
                    daily: 1 << 30,
                    lookahead: 1,
                    cadence: Some(Policy::default()),
                    ..Options::default()
                },
            )
            .unwrap();
            for branch in [&fork_a, &fork_b] {
                f2.with(|f| f.prompt = branch.clone());
                let plan = s2.begin(branch, 720, &[], &[], std::ptr::null_mut(), &[]);
                assert_eq!(700, plan.from);
                let mut fam = f2.clone();
                let sum = fam.pass(&mut s2, &plan);
                assert_eq!(fresh(branch), sum);
                assert!(f2.0.borrow().restored_ok);
            }
            x.close();
        }
    }

    /// Mirrors `rows_cadence_test.zig:296`.
    #[test]
    fn drain_respects_daily_budget_cap_staging_limit_and_expired_deadline() {
        let p = policy(500, 400, 0);
        let conv = build_branch(&[], 41, 900);
        // Expired deadline starts no work and reports the unwritten maximal tip.
        {
            let mut x = Fixture::open("drain-deadline", Spill::Off, false, p, 1 << 30, None);
            x.keep(&conv, 500);
            x.settle_async();
            x.keep(&conv, 700);
            assert_eq!(1, x.store.rows_drain(now_ns()));
            assert_eq!(1, x.rows().counts.writes);
            x.close();
        }
        // Exhausted daily budget skips promoted maximal tip through admission.
        {
            let mut x = Fixture::open("drain-budget", Spill::Off, true, p, 1 << 30, None);
            x.keep(&conv, 500);
            x.drain_sync();
            x.keep(&conv, 700);
            x.rows_mut().daily = x.rows().counts.written;
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(1, x.rows().counts.writes);
            assert_eq!(1, x.rows().counts.skipped);
            x.close();
        }
        // Tight sliced permit still writes one oversized file alone on drain.
        {
            let mut x = Fixture::open("drain-staging", Spill::Off, false, p, 1 << 30, None);
            x.keep(&conv, 500);
            x.settle_async();
            x.keep(&conv, 700);
            if let Some(w) = &x.rows().worker {
                w.set_limit(1);
            }
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(2, x.rows().counts.writes);
            assert_eq!(0, x.rows().counts.skipped);
            x.close();
        }
        // Tight eviction permit skips StagingFull.
        {
            let mut x = Fixture::open("evict-staging", Spill::Finish, false, p, 1 << 30, None);
            x.keep(&conv, 500);
            x.settle_async();
            x.keep(&conv, 700);
            if let Some(w) = &x.rows().worker {
                w.set_limit(1);
            }
            x.store.remove(1);
            assert_eq!(1, x.rows().counts.writes);
            assert_eq!(1, x.rows().counts.skipped);
            x.close();
        }
        // OverCap skips a promoted maximal tip cleanly on drain.
        {
            let mut x = Fixture::open("drain-cap", Spill::Off, true, p, 1 << 30, None);
            x.keep(&conv, 500);
            x.drain_sync();
            x.keep(&conv, 700);
            x.rows_mut().cap = 1;
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(1, x.rows().counts.writes);
            assert_eq!(1, x.rows().counts.skipped);
            x.close();
        }
        // UnderFreeDiskFloor skips cleanly on drain.
        {
            let mut x = Fixture::open("drain-floor", Spill::Off, true, p, 1 << 30, None);
            x.keep(&conv, 500);
            x.drain_sync();
            x.keep(&conv, 700);
            x.rows_mut().admission.floor = u64::MAX;
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(1, x.rows().counts.writes);
            assert_eq!(1, x.rows().counts.skipped);
            x.close();
        }
    }

    /// Mirrors `rows_cadence_test.zig:369`.
    #[test]
    fn planned_flush_tips_classifies_all_tips_before_freeing_starts() {
        let p = policy(4000, 1000, 0);
        let mut x = Fixture::open("planned-uaf", Spill::Off, true, p, 1 << 30, None);
        x.f.with(|f| f.planned = true);
        x.store.rules.planned = true;
        x.rows_mut().keying.planned = true;
        x.rows_mut().grid = 1;
        let conv = build_branch(&[], 61, 4400);
        // Cold seed at 4000, then defer A@4200, shorter prefix B@4100, C@4300.
        x.keep(&conv, 4000);
        x.drain_sync();
        x.keep(&conv, 4200);
        x.keep(&conv, 4100);
        x.keep(&conv, 4300);
        assert_eq!(3, x.rows().cadence.deferred.len());
        assert_eq!(0, x.store.rows_drain(waits::deadline()));
        assert_eq!(2, x.rows().counts.writes);
        assert_eq!(4300, x.rows().states[1].at);
        x.close();
    }

    /// Mirrors `rows_cadence_test.zig:390`.
    #[test]
    fn stale_or_restore_failed_tip_does_not_dominate_a_shorter_valid_tip_and_failed_admit_keeps_fallback() {
        // Stale (!whole) plus expired restore-failed tip cannot knock out a valid shorter tip.
        {
            let p = policy(500, 300, 0);
            let mut x = Fixture::open("ineligible-tip", Spill::Off, true, p, 1 << 30, None);
            let conv = build_branch(&[], 71, 900);
            x.keep(&conv, 500);
            x.drain_sync();
            x.keep(&conv, 600);
            x.keep(&conv, 700);
            x.keep(&conv, 750);
            let stale = {
                let s = &mut x.store;
                let e750 = &mut s.entries[3];
                e750.expired = true;
                e750.removed_as = Reason::RestoreFailed;
                Fake::saved_ptr(&s.entries[2].saved) as usize
            };
            x.f.with(|f| f.stale_saved = Some(stale));
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(2, x.rows().counts.writes);
            assert_eq!(600, x.rows().states[1].at);
            x.close();
        }
        // Failed admitted incremental write leaves earlier deferred prefix as fallback on drain.
        {
            let p = policy(500, 300, 0);
            let mut x = Fixture::open("fallback-tip", Spill::Off, true, p, 1 << 30, None);
            let conv = build_branch(&[], 72, 950);
            x.keep(&conv, 500);
            x.drain_sync();
            x.keep(&conv, 650);
            x.f.with(|f| f.gathers = Some(0));
            x.keep(&conv, 850);
            x.drain_sync();
            assert_eq!(1, x.rows().counts.failed);
            x.f.with(|f| f.gathers = None);
            x.rows_mut().admission.set_retry_at(0);
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(2, x.rows().counts.writes);
            assert_eq!(650, x.rows().states[1].at);
            x.close();
        }
        // Equal-length keep against an existing disk state refreshes disk recency clock.
        {
            let p = policy(500, 0, 0);
            let mut x = Fixture::open("touch-recency", Spill::Off, true, p, 1 << 30, None);
            let conv = build_branch(&[], 73, 700);
            x.keep(&conv, 500);
            x.drain_sync();
            let before = x.rows().states[0].used;
            x.store.remove(0);
            x.keep(&conv, 500);
            assert!(x.rows().states[0].used > before);
            assert_eq!(1, x.rows().counts.writes);
            x.close();
        }
    }

    /// Mirrors `rows_cadence_test.zig:453`.
    #[test]
    fn over_64_interleaved_conversations_still_fire_min_turns_accurately() {
        let p = policy(200, 0, 3);
        let mut x = Fixture::open("many-chains", Spill::Off, true, p, 1 << 30, None);
        let target = build_branch(&[], 900, 900);
        let shared_other = build_branch(&[], 901, 210);
        // Cold-seed target and one shared anchor for 70 distractor branches.
        x.keep(&target, 200);
        x.keep(&shared_other, 200);
        x.drain_sync();
        assert_eq!(2, x.rows().counts.writes);
        let dist: Vec<Vec<u32>> = (0..70)
            .map(|idx| build_branch(&shared_other, 1000 + idx as u32, 300))
            .collect();
        // Advance target and 70 distractors 6 turns; target lands on turns 3 and 6.
        let want_at = [200u32, 200, 320, 320, 320, 440];
        for (turn, want) in want_at.iter().enumerate() {
            let at = 240 + turn as u32 * 40;
            x.keep(&target, at);
            x.drain_sync();
            let best = x.rows().best(&target, &[], &[], 0).unwrap();
            assert_eq!(*want, x.rows().states[best].at);
            for (idx, buf) in dist.iter().enumerate() {
                x.keep(buf, 220 + turn as u32 * 8 + (idx % 3) as u32);
            }
        }
        // 2 seeds + 2 target writes + 70 distractor writes = 74 total writes.
        assert_eq!(74, x.rows().counts.writes);
        x.close();
    }

    /// Mirrors `rows_cadence_test.zig:479`.
    #[test]
    fn dropped_queued_seed_reseeds_concurrent_request_gen_scopes_isolate_and_planned_grid_works() {
        // 1. Dropped queued cold seed lets the next turn cold-seed fresh.
        {
            let p = policy(400, 300, 0);
            let mut x = Fixture::open("drop-seed", Spill::Off, true, p, 1 << 30, None);
            let conv = build_branch(&[], 81, 800);
            x.keep(&conv, 450);
            assert_eq!(1, x.rows().queue.len());
            x.store.remove(0);
            assert_eq!(0, x.rows().queue.len());
            x.keep(&conv, 500);
            assert_eq!(1, x.rows().queue.len());
            x.drain_sync();
            assert_eq!(1, x.rows().counts.writes);
            assert_eq!(500, x.rows().states[0].at);
            x.close();
        }
        // 2. Interleaved concurrent request_gen scopes keep two streams independent.
        {
            let mut x = Fixture::open("interleaved-gen", Spill::Off, true, policy(200, 0, 2), 1 << 30, None);
            let a = build_branch(&[], 82, 700);
            let b = build_branch(&[], 83, 700);
            x.keep(&a, 200);
            x.keep(&b, 200);
            x.drain_sync();
            let gen_a: u64 = 101;
            let gen_b: u64 = 102;
            x.store.request_gen = gen_a;
            x.keep(&a, 240);
            x.store.request_gen = gen_b;
            x.keep(&b, 240);
            x.store.request_gen = gen_a;
            x.keep(&a, 280);
            x.store.request_gen = gen_b;
            x.keep(&b, 280);
            x.store.request_gen = 0;
            x.drain_sync();
            // Both A and B emitted 2 marks in 1 generation -> min_turns not reached.
            assert_eq!(2, x.rows().counts.writes);
            x.keep(&a, 320);
            x.keep(&b, 320);
            x.drain_sync();
            assert_eq!(4, x.rows().counts.writes);
            x.close();
        }
        // 3. Planned grid mode (starts empty, grid=256) coalesces turns and flushes cleanly.
        {
            let mut x = Fixture::open("planned-grid", Spill::Off, true, policy(256, 0, 3), 1 << 30, None);
            x.f.with(|f| f.planned = true);
            x.store.rules.planned = true;
            x.store.rules.grid = 256;
            x.rows_mut().keying.planned = true;
            x.rows_mut().grid = 256;
            let conv = build_branch(&[], 84, 1200);
            x.keep(&conv, 256);
            x.drain_sync();
            x.keep(&conv, 512);
            x.keep(&conv, 768);
            assert_eq!(1, x.rows().counts.writes);
            assert_eq!(0, x.store.rows_drain(waits::deadline()));
            assert_eq!(2, x.rows().counts.writes);
            assert_eq!(768, x.rows().states[1].at);
            x.close();
        }
    }
}
