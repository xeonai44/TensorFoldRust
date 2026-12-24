//! States read back from disk are numbered like kept ones: a lent one is
//! borrowed again, never another.
//!
//! Port of `zig/src/core/rows_serial_test.zig` (58 lines).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Store};
    use crate::rows_fake::Fake;
    use crate::rows_slice::IDLE_SLICE_NS;
    use crate::rows_store::{self, Options, Spill};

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
            identity: 171,
            cap: 1 << 26,
            floor: 0,
            daily: 1 << 28,
            lookahead: 1,
            spill: Spill::Off,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    /// Mirrors `rows_serial_test.zig:15`.
    #[test]
    fn two_states_read_back_from_disk_carry_their_own_serials_and_a_reborrow_takes_the_one_lent() {
        let dir = std::env::temp_dir().join(format!("tf-serial-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_s = dir.to_string_lossy().into_owned();
        let pa: Vec<u32> = (0..2000).map(|i| 17 + i * 3).collect();
        let pb: Vec<u32> = (0..2000).map(|i| 29 + i * 7).collect();
        {
            // both prompts' states on disk, from a store that has gone
            let f = Fake::default();
            f.with(|x| {
                x.prompt = pa.clone();
                x.at = 1400;
            });
            let mut store = Store::new(f.clone(), rules(), 1 << 30);
            rows_store::attach(&mut store, options(&dir_s)).unwrap();
            for p in [&pa, &pb] {
                f.with(|x| x.prompt = p.clone());
                assert!(store.keep(p, 1400, std::ptr::null_mut(), &[], &[]));
                while store.rows_step(IDLE_SLICE_NS) {}
            }
        }
        let f = Fake::default();
        let mut store = Store::new(f.clone(), rules(), 1 << 30);
        rows_store::attach(&mut store, options(&dir_s)).unwrap();
        let mut read: [u64; 2] = [0; 2];
        for (p, slot) in [&pa, &pb].into_iter().zip(read.iter_mut()) {
            // each read back by its own lookup, then lent (released)
            f.with(|x| x.prompt = p.clone());
            let l = store.lookup(p, 0, &[], &[], &[]);
            let id = l.entry.expect("read back");
            *slot = id;
            store.release(id);
        }
        let (s0, s1) = (
            store.entry(read[0]).serial,
            store.entry(read[1]).serial,
        );
        assert!(s0 != 0 && s1 != 0 && s0 != s1);
        assert_eq!(None, store.reborrow(0)); // no entry is unnumbered, and none is lent as one
        assert_eq!(Some(read[1]), store.reborrow(s1));
        store.release(read[1]);
        // the lent one evicted while the other stays: its reborrow finds nothing, never the other
        let index = store
            .entries
            .iter()
            .position(|e| e.id == read[1])
            .expect("the lent entry");
        store.remove(index);
        assert_eq!(None, store.reborrow(s1));
        assert_eq!(0, store.entry(read[0]).borrowers);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
