//! A partial flush keeps on disk only the retained states' own disk states;
//! no dropped state's write publishes.
//!
//! Port of `zig/src/core/rows_flush_retain_test.zig` (68 lines).

#[cfg(test)]
mod tests {
    use crate::rows_ask::{Ask, Keys, Op};
    use crate::rows_async_fixture::{self as fixture, Fixture};
    use crate::rows_store::Spill;

    /// The newest of `prompts` kept at `ats` survives a retain-one flush
    /// alone, on disk and in the store's folder.
    ///
    /// Upstream: `rows_flush_retain_test.zig:7  fn retainNewest`.
    fn retain_newest(x: &mut Fixture, prompts: &[&[u32]], ats: &[u32]) {
        for (p, at) in prompts.iter().zip(ats.iter()) {
            x.keep(p, *at);
        }
        x.idle(prompts.len()).unwrap();
        assert_eq!(prompts.len(), x.store.entries.len());
        assert_eq!(prompts.len(), x.rows().states.len());
        let last = ats[ats.len() - 1];
        let mut kept_disk: u64 = 0;
        for s in &x.rows().states {
            if s.at == last {
                kept_disk = s.own + s.rows;
            }
        }
        let held_disk = x.rows().held();
        let mut ask = Ask::new(Op::Flush);
        ask.retain = 1;
        ask.answer(Some(&mut x.store), Keys::default());
        assert_eq!(1, x.store.entries.len());
        assert_eq!(1, x.rows().states.len());
        assert_eq!(last, x.rows().states[0].at);
        assert_eq!(
            x.store.entries[0].tokens.as_slice(),
            x.rows().states[0].tokens.as_slice()
        );
        assert_eq!(held_disk - kept_disk, ask.freed);
        assert_eq!(kept_disk, x.rows().held());
        assert_eq!(1, fixture::files(&x.rows().dir, ".st")); // what a restart reads back
    }

    /// Mirrors `rows_flush_retain_test.zig:29`.
    #[test]
    fn retain_one_drops_a_shorter_disk_state_on_the_retained_states_own_path() {
        let mut x = Fixture::open("flush-prefix", Spill::Off, true, 1 << 20).unwrap();
        let p = fixture::prompt(80);
        retain_newest(&mut x, &[&p, &p], &[300, 600]);
        x.close();
    }

    /// Mirrors `rows_flush_retain_test.zig:36`.
    #[test]
    fn retain_one_keeps_the_retained_states_disk_state_with_no_lookahead() {
        let mut x = Fixture::keyed("flush-ahead0", Spill::Off, true, 1 << 20, 0, 0, false)
            .unwrap();
        let p0 = fixture::prompt(81);
        let p1 = fixture::prompt(82);
        retain_newest(&mut x, &[&p0, &p1], &[300, 600]);
        x.close();
    }

    /// Mirrors `rows_flush_retain_test.zig:44`.
    #[test]
    fn retain_one_keeps_the_retained_states_disk_state_under_its_planned_chunk_starts() {
        let mut x = Fixture::keyed("flush-planned", Spill::Off, true, 1 << 20, 0, 1, true)
            .unwrap();
        x.family.with(|f| f.starts = vec![150, 300, 450, 600]);
        let p0 = fixture::prompt(83);
        let p1 = fixture::prompt(84);
        retain_newest(&mut x, &[&p0, &p1], &[300, 600]);
        x.close();
    }

    /// Mirrors `rows_flush_retain_test.zig:53`.
    #[test]
    fn retain_one_stops_a_dropped_states_staged_write_from_publishing() {
        let mut x = Fixture::open("flush-staged", Spill::Off, false, 1 << 30).unwrap();
        let p0 = fixture::prompt(85);
        let p1 = fixture::prompt(86);
        x.keep(&p0, 300); // staged on the writer; published only when the engine reaps it
        assert_eq!(0, x.rows().states.len());
        x.keep(&p1, 600);
        let mut ask = Ask::new(Op::Flush);
        ask.retain = 1;
        ask.answer(Some(&mut x.store), Keys::default());
        assert_eq!(1, x.store.entries.len());
        assert_eq!(600, x.store.entries[0].at);
        x.settle().unwrap();
        for s in &x.rows().states {
            assert_ne!(300, s.at);
        }
        assert!(x.rows().best(&p0, &[], &[], 0).is_none());
        x.close();
    }
}
