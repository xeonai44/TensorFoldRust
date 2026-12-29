//! KV isolation across sessions: a spilled and dropped state, a retired page,
//! and a disjoint session admitted between.
//!
//! Port of `zig/src/core/rows_isolation_test.zig` (151 lines): all three
//! walks are mirrored, the pooled-page one over the prompt-cache fake's
//! rows/pooled storage model.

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
    /// Mirrors `rows_isolation_test.zig:126`.
    #[test]
    fn storage_as_dropped_state_left_spare_and_bs_save_reused_is_never_resumed_for_as_prefix() {
        use crate::prompt_cache::Plan;
        use crate::prompt_cache_fake::Fake as Pooled;
        use crate::prompt_cache_fake::fresh as pooled_fresh;
        let f = Pooled::default();
        let mut s = Store::new(
            f.clone(),
            Rules {
                min_prompt: 0,
                ..Rules::default()
            },
            1 << 20,
        );
        let sa = [11u32, 12, 13, 14, 15, 16, 17, 18];
        let sb = [21u32, 22, 23, 24, 25, 26, 27, 28];
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 4;
            inner.sum = pooled_fresh(&sa[..4]);
            inner.pooled = true;
        }
        assert!(s.keep(&sa, 4, std::ptr::null_mut(), &[], &[]));
        s.remove(0); // A's page retired: its storage stays spare
        assert_eq!(94, s.spare());
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 4;
            inner.sum = pooled_fresh(&sb[..4]);
        }
        assert!(s.keep(&sb, 4, std::ptr::null_mut(), &[], &[])); // B reuses that page
        assert_eq!(0, s.spare());
        // (3) the lookup for A's prefix compares tokens first: B's entry at
        // the same position is not restored
        let l = s.lookup(&sa, 4, &[], &[], &[]);
        assert!(l.entry.is_none());
        {
            let mut inner = f.0.borrow_mut();
            inner.at = 999;
            inner.sum = 0;
        }
        let plan = s.begin(&sa, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(0, plan.from);
        assert_eq!(999, f.0.borrow().at);
        let mut fam = f.clone();
        let sum = fam.pass(&mut s, &sa, &Plan { from: 0, marks: Vec::new(), why: Default::default(), miss: None });
        assert_eq!(pooled_fresh(&sa), sum);
    }
}
