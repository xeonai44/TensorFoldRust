//! Regression tests for opt-in write cadence combined with sliced write-behind
//! gathers and age expiry.
//!
//! Port of `zig/src/core/rows_cadence_slice_test.zig` (264 lines): all five
//! walks are mirrored. The `RejectOne.whole` hook swap maps to the fake's
//! `stale_saved` pointer rejection, and the tenant salt walk uses the store's
//! `salt` field.

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::rows_async_fixture as fx;
    use crate::rows_cadence::Policy;
    use crate::rows_fake::Fake;
    use crate::rows_io::{nap, now_ns};
    use crate::rows_store::{self, Options, Rows, Spill};
    use crate::rows_test_wait as waits;

    struct Harness {
        root: String,
        f: Fake,
        store: Store<Fake>,
        seq: u64,
    }

    impl Harness {
        fn open(
            tag: &str,
            spill: Spill,
            staging_bytes: u64,
            max_age_s: u64,
            policy: Policy,
        ) -> Harness {
            let root = std::env::temp_dir().join(format!(
                "tf-cad-slice-{tag}-{}",
                std::process::id()
            ));
            let root = root.to_string_lossy().into_owned();
            let _ = std::fs::remove_dir_all(&root);
            let f = Fake::default();
            let rules = Rules {
                lookahead: 1,
                min_prompt: 0,
                min_gap: 1,
                ..Rules::default()
            };
            let mut store = Store::new(f.clone(), rules, 1 << 30);
            rows_store::attach(
                &mut store,
                Options {
                    root: root.clone(),
                    identity: 83,
                    cap: 1 << 30,
                    floor: 0,
                    daily: 1 << 30,
                    lookahead: 1,
                    spill,
                    sync_writes: false,
                    staging_bytes,
                    longest: 1100,
                    max_age_s,
                    cadence: Some(policy),
                    ..Options::default()
                },
            )
            .unwrap();
            Harness {
                root,
                f,
                store,
                seq: 0,
            }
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

        fn keep_at(&mut self, tokens: &[u32], at: u32) {
            self.seq += 1;
            self.store.request_gen = self.seq;
            self.f.with(|x| {
                x.prompt = tokens.to_vec();
                x.at = at;
            });
            let spans = self.f.0.borrow().spans.clone();
            assert!(self.store.keep_born(
                tokens,
                tokens.len() as u32,
                at,
                std::ptr::null_mut(),
                &[],
                &spans
            ));
        }

        fn entry_at(&self, at: u32) -> usize {
            self.store
                .entries
                .iter()
                .position(|e| e.at == at)
                .expect("the entry at the position")
        }

        fn queued_gen(&mut self, index: usize, starts: &[u32], generation: u64) {
            let store: &mut Store<Fake> = &mut self.store;
            let Store {
                disk,
                family,
                entries,
                ..
            } = store;
            let r = disk.as_mut().expect("the rows tier");
            let _ = crate::rows_write::queued_gen(r, family, entries, index, starts, generation);
        }

        fn drain(&mut self) -> usize {
            self.store.rows_drain(waits::deadline())
        }
    }

    fn make_seq(seed: u32, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| seed.wrapping_mul(10007).wrapping_add(i as u32))
            .collect()
    }

    fn wait_entered(gate: &fx::Gate) {
        let end = waits::deadline();
        while !gate.entered.load(Ordering::Acquire) {
            assert!(now_ns() < end, "WaitTimedOut");
            nap();
        }
    }

    /// Mirrors `rows_cadence_slice_test.zig:83`.
    #[test]
    fn mid_gather_sliced_seed_defers_extension_deduplicates_entry_and_reseeds_on_abandon() {
        let mut h = Harness::open(
            "mid-gather-seed",
            Spill::Off,
            6000,
            0,
            Policy {
                min_tokens: 256,
                min_new_tokens: 400,
                min_turns: 0,
            },
        );
        let gate = fx::Gate::default();
        h.rows_mut().file_io = gate.io();
        let conv = make_seq(91, 1300);

        // >3 files so step_budget(r, 0) pauses with sliced.active != null
        h.keep_at(&conv, 1000);
        assert!(h.store.rows_step(0));
        assert!(h.rows().sliced.active.is_some());
        assert_eq!(0, h.rows().queue.len());
        wait_entered(&gate);

        // Extension within delta < min_new_tokens defers behind live sliced active.
        h.keep_at(&conv, 1100);
        assert_eq!(1, h.rows().cadence.deferred.len());
        assert_eq!(0, h.rows().queue.len());

        // Re-queueing the entry currently in sliced.active is deduplicated by
        // already_tracked with zero leak.
        let i1000 = h.entry_at(1000);
        h.queued_gen(i1000, &[], 99);
        assert_eq!(1, h.rows().cadence.deferred.len());
        assert_eq!(0, h.rows().queue.len());

        // Dropping the active entry abandons its sliced gather; a subsequent keep
        // re-seeds fresh immediately.
        h.store.remove(i1000);
        assert!(h.rows().sliced.active.is_none());
        assert_eq!(1, h.rows().sliced.abandoned);
        gate.release.store(true, Ordering::Release);
        waits::published(&mut h.store).unwrap();
        assert_eq!(0, h.rows().states.len());

        h.keep_at(&conv, 1150);
        assert_eq!(1, h.rows().queue.len());
        waits::published(&mut h.store).unwrap();
        assert_eq!(1, h.rows().states.len());
        assert_eq!(1150, h.rows().states[0].at);
        h.close();
    }

    /// Mirrors `rows_cadence_slice_test.zig:130`.
    #[test]
    fn drain_finishes_live_sliced_gather_or_falls_back_to_deferred_tip_on_mid_gather_abandon() {
        let conv = make_seq(92, 1200);
        let policy = Policy {
            min_tokens: 256,
            min_new_tokens: 400,
            min_turns: 0,
        };
        // Subcase A: live sliced.active succeeds during drain; covered deferred
        // tip is dropped without extra write.
        {
            let mut h = Harness::open("drain-slice-ok", Spill::Off, 6000, 0, policy);
            h.keep_at(&conv, 500);
            waits::published(&mut h.store).unwrap();
            h.keep_at(&conv, 650); // deferred
            h.keep_at(&conv, 1000); // due (delta 500 >= 400)
            assert!(h.store.rows_step(0));
            assert!(h.rows().sliced.active.is_some());
            assert_eq!(1, h.rows().cadence.deferred.len());
            assert_eq!(0, h.drain());
            assert_eq!(2, h.rows().counts.writes);
            assert_eq!(2, h.rows().states.len());
            assert_eq!(1000, h.rows().states[1].at);
            h.close();
        }
        // Subcase B: live sliced.active abandons mid-gather (NotWhole); drain
        // pass 1 falls back to deferred tip 650.
        {
            let mut h = Harness::open("drain-slice-abandon", Spill::Off, 6000, 0, policy);
            h.keep_at(&conv, 500);
            waits::published(&mut h.store).unwrap();
            h.keep_at(&conv, 650); // deferred
            h.keep_at(&conv, 1000); // due -> enters sliced.active
            assert!(h.store.rows_step(0));
            assert!(h.rows().sliced.active.is_some());
            let bad = Fake::saved_ptr(&h.store.entries[h.entry_at(1000)].saved) as usize;
            h.f.with(|f| f.stale_saved = Some(bad));

            assert_eq!(0, h.drain());
            h.f.with(|f| f.stale_saved = None);
            assert_eq!(1, h.rows().sliced.abandoned);
            assert!(h.rows().counts.failed >= 1);
            assert_eq!(2, h.rows().counts.writes);
            assert_eq!(2, h.rows().states.len());
            assert_eq!(650, h.rows().states[1].at);
            h.close();
        }
    }

    /// Mirrors `rows_cadence_slice_test.zig:176`.
    #[test]
    fn spill_finish_eviction_of_deferred_prefix_succeeds_while_extension_is_mid_gather_then_abandons() {
        let mut h = Harness::open(
            "spill-vs-slice",
            Spill::Finish,
            6000,
            0,
            Policy {
                min_tokens: 256,
                min_new_tokens: 400,
                min_turns: 0,
            },
        );
        let conv = make_seq(93, 1200);
        h.keep_at(&conv, 500);
        waits::published(&mut h.store).unwrap();

        let gate = fx::Gate::default();
        {
            let r = h.rows_mut();
            r.file_io = gate.io();
            if let Some(w) = &r.worker {
                w.set_io(gate.io());
            }
        }

        h.keep_at(&conv, 700); // deferred
        h.keep_at(&conv, 1000); // due -> starts sliced gather
        assert!(h.store.rows_step(0));
        assert!(h.rows().sliced.active.is_some());
        wait_entered(&gate);

        // Evicting deferred 700 promotes & stages it via eviction pool
        // (promisedForEviction excludes 1000's blocks).
        let i700 = h.entry_at(700);
        h.store.remove(i700);
        // Evicting active 1000 abandons its sliced gather.
        let i1000 = h.entry_at(1000);
        h.store.remove(i1000);
        assert_eq!(1, h.rows().sliced.abandoned);

        gate.release.store(true, Ordering::Release);
        assert_eq!(0, h.drain());
        assert_eq!(0, h.rows().counts.skipped);
        assert_eq!(2, h.rows().counts.writes);
        assert_eq!(2, h.rows().states.len());
        assert_eq!(700, h.rows().states[1].at);
        h.close();
    }

    /// Mirrors `rows_cadence_slice_test.zig:208`.
    #[test]
    fn equal_length_sibling_deferred_behind_live_sliced_gather_flushes_on_drain_after_abandon() {
        let mut h = Harness::open(
            "sibling-slice-abandon",
            Spill::Off,
            6000,
            0,
            Policy {
                min_tokens: 256,
                min_new_tokens: 400,
                min_turns: 0,
            },
        );
        let gate = fx::Gate::default();
        h.rows_mut().file_io = gate.io();
        let conv = make_seq(94, 1000);

        h.store.salt = Some(1);
        h.keep_at(&conv, 800);
        assert!(h.store.rows_step(0));
        assert!(h.rows().sliced.active.is_some());
        wait_entered(&gate);

        // Distinct tenant with identical tokens at 800 defers behind the live
        // sliced gather (base == e.at).
        h.store.salt = Some(2);
        h.keep_at(&conv, 800);
        assert_eq!(1, h.rows().cadence.deferred.len());

        // Drop tenant 1 -> abandons active sliced gather; drain must publish
        // tenant 2's deferred copy.
        h.store.remove(0);
        assert_eq!(1, h.rows().sliced.abandoned);
        gate.release.store(true, Ordering::Release);
        assert_eq!(0, h.drain());
        assert_eq!(1, h.rows().counts.writes);
        assert_eq!(1, h.rows().states.len());
        assert_eq!(800, h.rows().states[0].at);
        h.close();
    }

    /// Mirrors `rows_cadence_slice_test.zig:237`.
    #[test]
    fn age_expiry_removing_persisted_base_resets_cadence_to_cold_seed_without_losing_deferred_tip() {
        let mut h = Harness::open(
            "expiry-reset",
            Spill::Off,
            1 << 20,
            60,
            Policy {
                min_tokens: 256,
                min_new_tokens: 0,
                min_turns: 3,
            },
        );
        let conv = make_seq(95, 800);

        h.keep_at(&conv, 500);
        waits::published(&mut h.store).unwrap();
        assert_eq!(1, h.rows().states.len());

        // Turn 1 past persisted base 500 defers 540.
        h.keep_at(&conv, 540);
        assert_eq!(1, h.rows().cadence.deferred.len());

        // Expire persisted base 500; deferred 540 stays intact in RAM.
        h.rows_mut().states[0].written_s = Some(1);
        {
            let store: &mut Store<Fake> = &mut h.store;
            let Store { disk, family, .. } = store;
            crate::rows_expiry::expire(disk.as_mut().expect("the rows tier"), family, true);
        }
        assert_eq!(0, h.rows().states.len());
        assert_eq!(1, h.rows().cadence.deferred.len());

        // Next turn sees longestBase == null -> cold-seeds 580 immediately; drain
        // drops dominated 540 without extra write.
        h.keep_at(&conv, 580);
        waits::published(&mut h.store).unwrap();
        assert_eq!(1, h.rows().states.len());
        assert_eq!(580, h.rows().states[0].at);
        assert_eq!(0, h.drain());
        assert_eq!(2, h.rows().counts.writes);
        assert_eq!(1, h.rows().states.len());
        h.close();
    }
}
