//! Adversarial audit regressions for imprint write cadence: chains, spill
//! reset, failure fallback, and LaneHost warm.
//!
//! Port of `zig/src/core/rows_cadence_audit_test.zig` (467 lines): its first
//! three chain/spill-reset walks and the salt-tenant walk are mirrored; the
//! in-flight failure walk needs the file-IO Gate, and the
//! LaneHost-warm/handover walks need their host and bundle modules.

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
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
            most: usize,
            policy: Policy,
        ) -> Harness {
            let root = std::env::temp_dir().join(format!(
                "tf-cad-audit-{tag}-{}",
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
            store.most = most;
            rows_store::attach(
                &mut store,
                Options {
                    root: root.clone(),
                    identity: 41,
                    cap: 1 << 30,
                    floor: 0,
                    daily: 1 << 30,
                    lookahead: 1,
                    planned,
                    spill,
                    sync_writes: sync,
                    staging_bytes: 4 << 20,
                    cadence: Some(policy),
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

        fn keep_at(&mut self, tokens: &[u32], at: u32, generation: u64) {
            self.store.request_gen = generation;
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

        fn drain_sync(&mut self) {
            while self.store.rows_step(IDLE_SLICE_NS) {}
        }
    }

    fn make_seq(seed: u32, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| seed.wrapping_mul(10007).wrapping_add(i as u32))
            .collect()
    }

    /// Mirrors `rows_cadence_audit_test.zig:74`.
    #[test]
    fn over_64_interleaved_evicted_conversations_honor_min_turns_without_starvation() {
        let p = Policy {
            min_tokens: 200,
            min_new_tokens: 0,
            min_turns: 2,
        };
        let mut h = Harness::open("interleaved-evict", Spill::Off, true, false, 4, p);
        let seqs: Vec<Vec<u32>> = (0..70)
            .map(|i| make_seq(1000 + i as u32, 600))
            .collect();
        let mut generation: u64 = 1;
        // 70 conversations x 7 turns with RAM capped at 4 entries.
        for turn in 0..7usize {
            let at = 220 + turn as u32 * 40;
            for s in &seqs {
                h.keep_at(s, at, generation);
                generation += 1;
                h.drain_sync();
            }
        }
        assert_eq!(280, h.rows().counts.writes);
        assert!(h.rows().cadence.chains.len() <= 70);
        h.close();
    }

    /// Mirrors `rows_cadence_audit_test.zig:94`.
    #[test]
    fn twenty_multi_mark_evicted_conversations_honor_min_turns_with_1_chain_slot_each() {
        let p = Policy {
            min_tokens: 200,
            min_new_tokens: 0,
            min_turns: 2,
        };
        let mut h = Harness::open("multimark-evict", Spill::Off, true, false, 4, p);
        let seqs: Vec<Vec<u32>> = (0..20)
            .map(|i| make_seq(2000 + i as u32, 900))
            .collect();
        let mut generation: u64 = 1;
        for turn in 0..7usize {
            for s in &seqs {
                for m in 0..4usize {
                    let at = 220 + turn as u32 * 80 + m as u32 * 10;
                    h.keep_at(s, at, generation);
                    h.drain_sync();
                }
                generation += 1;
            }
        }
        assert_eq!(80, h.rows().counts.writes);
        assert!(h.rows().cadence.chains.len() <= 40);
        // One more deferred turn prunes the prior turn's admitted slots back to 1 per conversation.
        for s in &seqs {
            h.keep_at(s, 220 + 7 * 80, generation);
            generation += 1;
            h.drain_sync();
        }
        assert_eq!(80, h.rows().counts.writes);
        assert!(h.rows().cadence.chains.len() <= 20);
        h.close();
    }

    /// Mirrors `rows_cadence_audit_test.zig:122`.
    #[test]
    fn deferred_tip_written_by_spill_resets_turn_count_at_new_persisted_base() {
        let p = Policy {
            min_tokens: 200,
            min_new_tokens: 0,
            min_turns: 3,
        };
        let mut h = Harness::open("spill-reset", Spill::Finish, true, false, 64, p);
        let seq = make_seq(300, 900);
        // T1: cold seed at 500.
        h.keep_at(&seq, 500, 1);
        h.drain_sync();
        assert_eq!(1, h.rows().counts.writes);
        // T2@540 (turn 1) and T3@580 (turn 2) stay deferred.
        h.keep_at(&seq, 540, 2);
        h.keep_at(&seq, 580, 3);
        assert_eq!(1, h.rows().counts.writes);
        // Evict T3@580 so spill persists 580 as the new base.
        let idx_580 = h
            .store
            .entries
            .iter()
            .position(|e| e.at == 580)
            .expect("the 580 entry");
        h.store.remove(idx_580);
        assert_eq!(2, h.rows().counts.writes);
        // T4@620 is turn 1 past 580, T5@660 is turn 2 (both deferred), T6@700 is turn 3 (writes).
        h.keep_at(&seq, 620, 4);
        h.drain_sync();
        assert_eq!(2, h.rows().counts.writes);
        h.keep_at(&seq, 660, 5);
        h.drain_sync();
        assert_eq!(2, h.rows().counts.writes);
        h.keep_at(&seq, 700, 6);
        h.drain_sync();
        assert_eq!(3, h.rows().counts.writes);
        h.close();
    }

    /// Mirrors `rows_cadence_audit_test.zig:152`.
    #[test]
    fn equal_length_keep_while_first_copy_is_queued_survives_if_first_copy_drops() {
        let p = Policy {
            min_tokens: 200,
            min_new_tokens: 0,
            min_turns: 5,
        };
        let mut h = Harness::open("equal-queued", Spill::Off, true, false, 64, p);
        let seq = make_seq(400, 900);
        // Tenant 1 cold-seeds @600 and stays queued (not yet written).
        h.store.salt = Some(1);
        h.keep_at(&seq, 600, 1);
        assert_eq!(1, h.rows().queue.len());
        // Tenant 2 keeps identical @600 while tenant 1 is only queued: stays
        // tracked in deferred.
        h.store.salt = Some(2);
        h.keep_at(&seq, 600, 2);
        assert_eq!(1, h.rows().cadence.deferred.len());
        // Tenant 1 is evicted unwritten (spill off): drops from queue; tenant 2
        // flushes on drain.
        h.store.remove(0);
        assert_eq!(0, h.rows().queue.len());
        assert_eq!(0, h.store.rows_drain(waits::deadline()));
        assert_eq!(1, h.rows().counts.writes);
        h.close();
    }
}
