//! Cadence floor, default-off byte-identity, spill modes, env validation, and
//! owned-starts leak tests.
//!
//! Port of `zig/src/core/rows_cadence_floor_test.zig` (499 lines): six of the
//! nine walks are mirrored; the leak walk's Gate/borrowed-clear parts, the
//! environment-variable walk (parallel tests share process env here) and the
//! failing-allocator OOM sweep wait on their seams.

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_async_fixture as fx;
    use crate::rows_cadence::Policy;
    use crate::rows_fake::Fake;
    use crate::rows_slice::IDLE_SLICE_NS;
    use crate::rows_store::{self, Options, Rows, Spill};
    use crate::rows_test_wait as waits;

    struct Harness {
        root: String,
        f: Fake,
        store: Store<Fake>,
    }

    impl Harness {
        fn open(
            tag: &str,
            spill: Spill,
            sync: bool,
            planned: bool,
            policy: Option<Policy>,
        ) -> Harness {
            let root = std::env::temp_dir().join(format!(
                "tf-cad-floor-{tag}-{}",
                std::process::id()
            ));
            let root = root.to_string_lossy().into_owned();
            let _ = std::fs::remove_dir_all(&root);
            let f = Fake::default();
            f.with(|x| x.planned = planned);
            let rules = Rules {
                lookahead: 1,
                min_prompt: 0,
                min_gap: 1,
                planned,
                ..Rules::default()
            };
            let mut store = Store::new(f.clone(), rules, 1 << 30);
            rows_store::attach(
                &mut store,
                Options {
                    root: root.clone(),
                    identity: 19,
                    cap: 1 << 30,
                    floor: 0,
                    daily: 1 << 30,
                    lookahead: 1,
                    planned,
                    spill,
                    sync_writes: sync,
                    staging_bytes: 2 << 20,
                    cadence: policy,
                    ..Options::default()
                },
            )
            .unwrap();
            Harness { root, f, store }
        }

        fn close(mut self) {
            self.store.clear();
            let _ = std::fs::remove_dir_all(&self.root);
        }

        fn rows(&self) -> &Rows {
            self.store.disk.as_ref().expect("the rows tier")
        }

        fn rows_mut(&mut self) -> &mut Rows {
            self.store.disk.as_mut().expect("the rows tier")
        }

        fn keep_at(&mut self, tokens: &[u32], born: u32, at: u32, starts: &[u32]) {
            self.f.with(|x| {
                x.prompt = tokens.to_vec();
                x.at = at;
                x.starts = starts.to_vec();
            });
            let spans = self.f.0.borrow().spans.clone();
            assert!(self.store.keep_born(
                tokens,
                born,
                at,
                std::ptr::null_mut(),
                starts,
                &spans
            ));
        }

        fn drain_sync(&mut self) {
            while self.store.rows_step(IDLE_SLICE_NS) {}
        }
    }

    fn make_seq(seed: u32, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| seed.wrapping_mul(10007).wrapping_add(i as u32))
            .collect()
    }

    fn dir_files_sorted(dir: &str) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.ends_with(".st") || n.ends_with(".blk"))
                    .collect()
            })
            .unwrap_or_default();
        out.sort();
        out
    }

    /// Mirrors `rows_cadence_floor_test.zig:91`.
    #[test]
    fn default_off_produces_byte_identical_files_counts_queue_and_spill_behavior() {
        let mut off = Harness::open(
            "default-off",
            Spill::Finish,
            true,
            true,
            Some(Policy::default()),
        );
        let mut unset = Harness::open(
            "default-unset",
            Spill::Finish,
            true,
            true,
            None,
        );
        let p1 = make_seq(1, 1000);
        let p2 = make_seq(2, 1000);
        let starts = [0u32, 256, 512, 600, 768, 900];
        for h in [&mut off, &mut unset] {
            h.keep_at(&p1, 1000, 600, &starts);
            assert_eq!(1, h.rows().queue.len());
            assert_eq!(0, h.rows().cadence.deferred.len());
            h.drain_sync();
            h.keep_at(&p1, 1000, 900, &starts);
            h.keep_at(&p2, 1000, 600, &starts);
            h.store.remove(0);
            let _ = h.store.rows_drain(waits::deadline());
        }
        assert_eq!(off.rows().counts, unset.rows().counts);
        assert_eq!(3, off.rows().counts.writes);
        assert_eq!(0, off.rows().counts.skipped);
        assert_eq!(0, off.rows().counts.failed);
        assert_eq!(3, off.rows().states.len());
        assert_eq!(off.rows().states.len(), unset.rows().states.len());
        let mut saw_900 = false;
        let mut count_600 = 0usize;
        for st in &off.rows().states {
            if st.at == 900 {
                saw_900 = true;
            }
            if st.at == 600 {
                count_600 += 1;
            }
        }
        assert!(saw_900);
        assert_eq!(2, count_600);
        let a_files = dir_files_sorted(&off.rows().dir);
        let b_files = dir_files_sorted(&unset.rows().dir);
        assert_eq!(a_files.len(), b_files.len());
        for (an, bn) in a_files.iter().zip(b_files.iter()) {
            assert_eq!(an, bn);
            assert_eq!(
                fx::digest(&off.rows().dir, an).unwrap(),
                fx::digest(&unset.rows().dir, bn).unwrap()
            );
        }
        off.close();
        unset.close();
    }

    /// Mirrors `rows_cadence_floor_test.zig:140`.
    #[test]
    fn min_tokens_floor_uses_entry_at_strictly_never_born_or_lookahead_tokens() {
        let p = Policy {
            min_tokens: 600,
            min_new_tokens: 0,
            min_turns: 0,
        };
        let mut h = Harness::open("floor-at", Spill::Finish, true, false, Some(p));
        let seq = make_seq(10, 900);
        // at=599 has born=900 and tokens.len=600 (at+lookahead=1), below the floor.
        h.keep_at(&seq, 900, 599, &[]);
        assert_eq!(1, h.store.entries.len());
        assert_eq!(599, h.store.entries[0].at);
        assert_eq!(600, h.store.entries[0].tokens.len());
        assert_eq!(900, h.store.entries[0].born);
        assert_eq!(0, h.rows().queue.len());
        assert_eq!(0, h.rows().cadence.deferred.len());
        assert_eq!(0, h.rows().counts.skipped);
        assert_eq!(0, h.rows().counts.writes);
        // Neither eviction nor clean drain writes a sub-floor entry.
        h.store.remove(0);
        assert_eq!(0, h.rows().counts.writes);
        assert_eq!(0, h.rows().counts.skipped);
        h.keep_at(&seq, 900, 599, &[]);
        assert_eq!(0, h.store.rows_drain(waits::deadline()));
        assert_eq!(0, h.rows().counts.writes);
        assert_eq!(0, h.rows().counts.skipped);
        // Exactly at=600 meets the floor and seeds immediately.
        h.keep_at(&seq, 900, 600, &[]);
        assert_eq!(1, h.rows().queue.len());
        h.drain_sync();
        assert_eq!(1, h.rows().counts.writes);
        assert_eq!(600, h.rows().states[0].at);
        h.close();
    }

    /// Mirrors `rows_cadence_floor_test.zig:171`.
    #[test]
    fn spill_modes_handle_below_floor_and_deferred_entries() {
        let p = Policy {
            min_tokens: 500,
            min_new_tokens: 400,
            min_turns: 0,
        };
        let seq = make_seq(20, 1000);
        // Spill.off drops a deferred entry on eviction without writing it.
        {
            let mut h = Harness::open("spill-off", Spill::Off, true, false, Some(p));
            h.keep_at(&seq, 1000, 400, &[]);
            h.keep_at(&seq, 1000, 500, &[]);
            h.drain_sync();
            h.keep_at(&seq, 1000, 650, &[]);
            assert_eq!(1, h.rows().cadence.deferred.len());
            h.store.remove(2);
            assert_eq!(0, h.rows().cadence.deferred.len());
            assert_eq!(1, h.rows().counts.writes);
            h.close();
        }
        // Spill.evicted keeps cold seed queued until eviction/drain and spills deferred on eviction.
        {
            let mut h = Harness::open("spill-evicted", Spill::Evicted, true, false, Some(p));
            h.keep_at(&seq, 1000, 400, &[]);
            h.keep_at(&seq, 1000, 500, &[]);
            assert!(!h.store.rows_pending() && !h.store.rows_step(IDLE_SLICE_NS));
            h.keep_at(&seq, 1000, 650, &[]);
            assert_eq!(1, h.rows().cadence.deferred.len());
            // Sub-floor eviction writes nothing.
            h.store.remove(0);
            assert_eq!(0, h.rows().counts.writes);
            // Deferred entry eviction promotes and spills it.
            h.store.remove(1);
            assert_eq!(0, h.rows().cadence.deferred.len());
            assert_eq!(1, h.rows().counts.writes);
            assert_eq!(650, h.rows().states[0].at);
            h.close();
        }
        // Spill.finish writes cold seed on idle and spills deferred on eviction.
        {
            let mut h = Harness::open("spill-finish", Spill::Finish, true, false, Some(p));
            h.keep_at(&seq, 1000, 500, &[]);
            assert!(h.store.rows_pending());
            h.drain_sync();
            assert_eq!(1, h.rows().counts.writes);
            h.keep_at(&seq, 1000, 650, &[]);
            assert!(!h.store.rows_pending());
            h.store.remove(1);
            assert_eq!(2, h.rows().counts.writes);
            assert_eq!(650, h.rows().states[1].at);
            h.close();
        }
    }

    /// Mirrors `rows_cadence_floor_test.zig:358`.
    #[test]
    fn default_off_transient_keep_still_flushes_prior_sync_job_when_second_sight_refuses() {
        let mut h = Harness::open(
            "default-off-transient",
            Spill::Off,
            true,
            false,
            Some(Policy::default()),
        );
        let p1 = make_seq(50, 700);
        let p2 = make_seq(51, 700);
        // Keep p1 without transient yet so p1 starts a sync job without finishing it.
        h.keep_at(&p1, 700, 600, &[]);
        assert!(h.store.rows_step(IDLE_SLICE_NS));
        assert!(h.rows().job.is_some());
        // Enable transient and second sight; first sighting of p2 is refused,
        // yet default-off preserves p1's job.
        h.f.with(|x| x.transient_from = Some(0));
        h.rows_mut().second_sight.set_enabled(true);
        h.keep_at(&p2, 700, 600, &[]);
        assert!(h.rows().job.is_none());
        assert_eq!(1, h.rows().counts.writes);
        h.close();
    }

    /// Mirrors `rows_cadence_floor_test.zig:387`.
    #[test]
    fn second_sight_and_cadence_compose_cleanly_without_leaking_planned_starts() {
        let p = Policy {
            min_tokens: 512,
            min_new_tokens: 512,
            min_turns: 0,
        };
        let mut h = Harness::open("second-sight", Spill::Off, true, true, Some(p));
        h.rows_mut().second_sight.set_enabled(true);
        let seq = make_seq(90, 1100);
        let starts = [0u32, 256, 512, 768];
        // First sight at 512 is refused by second sight (0 writes); second sight cold-seeds.
        h.keep_at(&seq, 1100, 512, &starts);
        assert_eq!(0, h.rows().queue.len());
        h.keep_at(&seq, 1100, 512, &starts);
        assert_eq!(1, h.rows().queue.len());
        h.drain_sync();
        assert_eq!(1, h.rows().counts.writes);
        // First sight at 768 is refused; second sight enters cadence deferred and flushes on drain.
        h.keep_at(&seq, 1100, 768, &starts);
        assert_eq!(0, h.rows().cadence.deferred.len());
        h.keep_at(&seq, 1100, 768, &starts);
        assert_eq!(1, h.rows().cadence.deferred.len());
        assert_eq!(0, h.store.rows_drain(waits::deadline()));
        assert_eq!(2, h.rows().counts.writes);
        h.close();
    }

    /// Mirrors `rows_cadence_floor_test.zig:469`.
    #[test]
    fn non_cadence_refusal_still_preserves_prior_sync_job_and_below_floor_skips_second_sight() {
        let p = Policy {
            min_tokens: 512,
            min_new_tokens: 0,
            min_turns: 100,
        };
        let mut h = Harness::open("refusal-and-ss", Spill::Off, true, false, Some(p));
        let p1 = make_seq(210, 700);
        let p2 = make_seq(211, 700);
        // Start a sync job for p1 without finishing it yet.
        h.keep_at(&p1, 700, 600, &[]);
        assert!(h.store.rows_step(IDLE_SLICE_NS));
        assert!(h.rows().job.is_some());
        // Transient p2 refused by second sight still falls through to preserve prior sync job.
        h.f.with(|x| x.transient_from = Some(0));
        h.rows_mut().second_sight.set_enabled(true);
        h.keep_at(&p2, 700, 600, &[]);
        assert!(h.rows().job.is_none());
        assert_eq!(1, h.rows().counts.writes);
        // 300 below-floor keeps must not evict p2's first sighting from the 256-slot ledger.
        h.f.with(|x| x.transient_from = None);
        for i in 0..300u32 {
            let small = make_seq(500 + i, 300);
            h.keep_at(&small, 300, 200, &[]);
        }
        h.keep_at(&p2, 700, 600, &[]);
        h.drain_sync();
        assert_eq!(2, h.rows().counts.writes);
        h.close();
    }
    /// Mirrors `rows_cadence_floor_test.zig:221`.
    #[test]
    fn deferred_planned_starts_are_released_on_spill_failed_write_drop_clear_forget_all_and_deinit() {
        let p = Policy {
            min_tokens: 512,
            min_new_tokens: 512,
            min_turns: 0,
        };
        let seq = make_seq(30, 1200);
        let starts = [0u32, 256, 512, 640, 768, 896, 1024];
        // 1. Spill promotion succeeds (sync and async): cloned starts must not leak.
        for sync in [true, false] {
            let mut h = Harness::open(
                if sync { "leak-spill-sync" } else { "leak-spill-async" },
                Spill::Finish,
                sync,
                true,
                Some(p),
            );
            h.keep_at(&seq, 1200, 512, &starts);
            if sync {
                h.drain_sync();
            } else {
                waits::published(&mut h.store).unwrap();
            }
            h.keep_at(&seq, 1200, 768, &starts);
            assert_eq!(1, h.rows().cadence.deferred.len());
            assert!(!h.rows().cadence.deferred[0].starts.is_empty());
            h.store.remove(1);
            if !sync {
                waits::published(&mut h.store).unwrap();
            }
            assert_eq!(0, h.rows().cadence.deferred.len());
            assert_eq!(2, h.rows().counts.writes);
            h.close();
        }
        // 2. Spill promotion hits failed write: starts must not leak.
        for sync in [true, false] {
            let mut h = Harness::open(
                if sync { "leak-fail-sync" } else { "leak-fail-async" },
                Spill::Finish,
                sync,
                true,
                Some(p),
            );
            h.keep_at(&seq, 1200, 512, &starts);
            if sync {
                h.drain_sync();
            } else {
                waits::published(&mut h.store).unwrap();
            }
            h.keep_at(&seq, 1200, 768, &starts);
            assert_eq!(1, h.rows().cadence.deferred.len());
            assert!(!h.rows().cadence.deferred[0].starts.is_empty());
            h.f.with(|f| f.gathers = Some(0));
            h.store.remove(1);
            assert_eq!(0, h.rows().cadence.deferred.len());
            let r = h.rows();
            assert!(r.counts.failed > 0 || r.counts.skipped > 0);
            h.close();
        }
        // 3. Failed async worker I/O after staging a promoted deferred entry
        // on drain: zero leak.
        {
            let mut h = Harness::open("leak-drain-iofail", Spill::Off, false, true, Some(p));
            h.keep_at(&seq, 1200, 512, &starts);
            waits::published(&mut h.store).unwrap();
            let gate = fx::Gate::new(fx::Mode::Full, true, true);
            {
                let r = h.rows_mut();
                r.file_io = gate.io();
                if let Some(w) = &r.worker {
                    w.set_io(gate.io());
                }
            }
            h.keep_at(&seq, 1200, 768, &starts);
            assert_eq!(1, h.rows().cadence.deferred.len());
            assert!(!h.rows().cadence.deferred[0].starts.is_empty());
            let _ = h.store.rows_drain(waits::deadline());
            assert_eq!(0, h.rows().cadence.deferred.len());
            assert_eq!(1, h.rows().counts.failed);
            h.close();
        }
        // 4. Drop (Spill.off eviction), Store.clear (including a borrowed
        // entry), forgetAll(): zero leak.
        {
            let mut h = Harness::open("leak-drop-clear", Spill::Off, true, true, Some(p));
            h.keep_at(&seq, 1200, 512, &starts);
            h.drain_sync();
            h.keep_at(&seq, 1200, 640, &starts);
            h.keep_at(&seq, 1200, 768, &starts);
            assert_eq!(2, h.rows().cadence.deferred.len());
            h.store.remove(1);
            assert_eq!(1, h.rows().cadence.deferred.len());
            let _ = h.store.disk.as_mut().unwrap().forget_all();
            assert_eq!(0, h.rows().cadence.deferred.len());
            h.keep_at(&seq, 1200, 512, &starts);
            h.drain_sync();
            h.keep_at(&seq, 1200, 640, &starts);
            let borrowed = h.store.entries.last().unwrap().id;
            h.store.entries.last_mut().unwrap().borrowers += 1;
            h.store.clear();
            assert!(h.store.disk.is_none());
            assert_eq!(1, h.store.entries.len());
            assert!(h.store.entries[0].expired);
            h.store.release(borrowed);
            assert!(h.store.entries.is_empty());
            h.close();
        }
        // 5. deinit() with pending deferred entries: zero leak.
        {
            let mut h = Harness::open("leak-deinit", Spill::Off, true, true, Some(p));
            h.keep_at(&seq, 1200, 512, &starts);
            h.drain_sync();
            h.keep_at(&seq, 1200, 768, &starts);
            assert_eq!(1, h.rows().cadence.deferred.len());
            let rows = h.store.disk.take().unwrap();
            drop(rows);
            h.close();
        }
    }
}
