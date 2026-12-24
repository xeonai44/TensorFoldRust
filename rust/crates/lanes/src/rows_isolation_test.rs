//! KV isolation across sessions: a spilled and dropped state, a retired page,
//! and a disjoint session admitted between.
//!
//! Port of `zig/src/core/rows_isolation_test.zig` (151 lines): its two
//! row-store walks are mirrored; the pooled-page walk waits on the
//! prompt-cache fake's rows/pooled storage (not yet in the port).

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::rows_fake::{Fake, fresh};
    use crate::rows_store::{self, Options, Spill};

    fn rules() -> Rules {
        Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        }
    }

    fn root(tag: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tf-isolation-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_string_lossy().into_owned()
    }

    /// Session `c`'s prompt of `n` tokens: no token is shared with another
    /// session's, and every length is the same.
    fn session(c: u32, n: u32) -> Vec<u32> {
        (0..n).map(|i| 50_000 + c * 10_000 + i).collect()
    }

    /// The session's next turn: its first 601 tokens, then two new ones.
    fn next(p: &[u32]) -> Vec<u32> {
        let mut out = p[..601].to_vec();
        out.extend_from_slice(&[1, 2]);
        out
    }

    fn request(f: &Fake, s: &mut Store<Fake>, p: &[u32], history: u32) -> (u32, u64) {
        f.with(|x| x.prompt = p.to_vec());
        let (starts, spans) = {
            let x = f.0.borrow();
            (x.starts.clone(), x.spans.clone())
        };
        let plan = s.begin(p, history, &[], &starts, std::ptr::null_mut(), &spans);
        let mut fam = f.clone();
        let sum = fam.pass(s, &plan);
        (plan.from, sum)
    }

    /// A RAM budget that holds one state of `at` tokens, not two.
    fn one(f: &Fake, at: u32) -> u64 {
        Snapshots::bytes(f, at) + 1000
    }

    fn block_files(dir: &str) -> usize {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return 0;
        };
        rd.filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".blk"))
            .count()
    }

    fn options(dir: &str) -> Options {
        Options {
            sync_writes: true,
            root: dir.to_string(),
            identity: 7,
            cap: 1 << 34,
            floor: 0,
            daily: 1 << 40,
            lookahead: 1,
            spill: Spill::Evicted,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        }
    }

    /// Mirrors `rows_isolation_test.zig:51`.
    #[test]
    fn b_admitted_after_a_is_spilled_and_dropped_never_resumes_as_rows_and_a_resumes_its_own() {
        let dir = root("spill");
        let f = Fake::default();
        let mut store = Store::new(f.clone(), rules(), one(&f, 600));
        rows_store::attach(&mut store, options(&dir)).unwrap();
        let sa = session(1, 700);
        let sb = session(2, 700);
        let _ = request(&f, &mut store, &sa, 600);
        let b1 = request(&f, &mut store, &sb, 600); // A leaves RAM for disk
        assert_eq!(1, store.disk.as_ref().unwrap().states.len());
        assert_eq!(1, store.entries.len());
        assert_eq!(&sb[..600], &store.entries[0].tokens[..600]);
        // (1) B's first turn and its next resume nothing of A's: B prefills,
        // then resumes its own RAM state
        assert_eq!(0, b1.0);
        assert_eq!(fresh(&sb), b1.1);
        let b_next = next(&sb);
        let b2 = request(&f, &mut store, &b_next, 602);
        assert_eq!(600, b2.0);
        assert!(f.0.borrow().restored_ok);
        assert_eq!(fresh(&b_next), b2.1);
        assert_eq!(0, store.disk.as_ref().unwrap().counts.reads); // A's spilled file was not read for B
        // (2) A's next turn resumes A's spilled state, equal to a fresh pass
        let a_next = next(&sa);
        let a2 = request(&f, &mut store, &a_next, 602);
        assert_eq!(600, a2.0);
        assert!(f.0.borrow().restored_ok);
        assert_eq!(fresh(&a_next), a2.1);
        assert_eq!(1, store.disk.as_ref().unwrap().counts.reads);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `rows_isolation_test.zig:90`.
    #[test]
    fn after_as_state_and_blocks_are_retired_and_bs_written_as_lookup_takes_nothing() {
        let dir = root("retire");
        let f = Fake::default();
        let mut store = Store::new(f.clone(), rules(), one(&f, 600));
        rows_store::attach(&mut store, options(&dir)).unwrap();
        let sa = session(1, 700);
        let sb = session(2, 700);
        let _ = request(&f, &mut store, &sa, 600);
        let _ = request(&f, &mut store, &sb, 600); // A on disk
        assert_eq!(1, store.disk.as_ref().unwrap().states.len());
        assert!(block_files(&store.disk.as_ref().unwrap().dir) > 0);
        {
            let Store { disk, family, .. } = &mut store;
            disk.as_mut().unwrap().remove(family, 0); // A's state retired: its file and blocks go
        }
        assert_eq!(0, store.disk.as_ref().unwrap().states.len());
        assert_eq!(0, block_files(&store.disk.as_ref().unwrap().dir));
        let _ = request(&f, &mut store, &session(3, 700), 600); // B's state takes the disk A's left
        assert_eq!(1, store.disk.as_ref().unwrap().states.len());
        assert!(block_files(&store.disk.as_ref().unwrap().dir) > 0);
        // (3) A's prefix matches no state's tokens: nothing is read or
        // restored, and A prefills its own tokens
        let a_next = next(&sa);
        assert!(store.disk.as_ref().unwrap().best(&a_next, &[], &[], 0).is_none());
        let reads = store.disk.as_ref().unwrap().counts.reads;
        let got = request(&f, &mut store, &a_next, 602);
        assert_eq!(0, got.0);
        assert_eq!(reads, store.disk.as_ref().unwrap().counts.reads);
        assert!(f.0.borrow().restored_ok);
        assert_eq!(fresh(&a_next), got.1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
