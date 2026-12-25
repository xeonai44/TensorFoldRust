//! A stream's new memory taken back from kept states: least valuable first,
//! never the state that stream restores.
//!
//! Port of `zig/src/core/prompt_cache_give_test.zig` (119 lines): all four
//! walks.

#[cfg(test)]
mod tests {
    use crate::prompt_cache::{Rules, Snapshots, Store};
    use crate::prompt_cache_fake::{fresh, Fake};

    const C1: [u32; 5] = [1, 1, 1, 1, 9];
    const C1_NEXT: [u32; 8] = [1, 1, 1, 1, 9, 5, 5, 9];
    const C2: [u32; 7] = [2, 2, 2, 2, 2, 2, 9];
    const C3: [u32; 9] = [3, 3, 3, 3, 3, 3, 3, 3, 9];
    const C3_NEXT: [u32; 11] = [3, 3, 3, 3, 3, 3, 3, 3, 9, 4, 9];

    fn begin_pass(f: &mut Fake, s: &mut Store<Fake>, prompt: &[u32], history: u32) {
        let p = s.begin(prompt, history, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(fresh(prompt), f.pass(s, prompt, &p));
    }

    /// Four kept states, oldest first: c2 at 6, c3 at 8, c1 at 4 (resumed,
    /// then moved past) and c1 at 7.
    fn conversations(f: &mut Fake, s: &mut Store<Fake>) {
        begin_pass(f, s, &C1, 4);
        begin_pass(f, s, &C2, 6);
        begin_pass(f, s, &C3, 8);
        begin_pass(f, s, &C1_NEXT, 7);
    }

    fn ats(s: &Store<Fake>) -> Vec<u32> {
        let mut out: Vec<u32> = s.entries().iter().map(|e| e.at).collect();
        out.sort_unstable();
        out
    }

    fn saved_target(s: &Store<Fake>, id: u64) -> usize {
        <Fake as Snapshots>::saved_ptr(&s.entry(id).saved) as usize
    }

    /// Upstream: `prompt_cache_give_test.zig:33  test "a new slot's memory
    /// comes from kept states: the superseded one, then the oldest, never the
    /// one the stream restores"`.
    #[test]
    fn a_new_slots_memory_comes_from_kept_states_superseded_then_oldest_never_restored() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        conversations(&mut f, &mut s);
        assert_eq!(ats(&s), vec![4, 6, 7, 8]);
        assert_eq!(s.held(), 104 + 106 + 108 + 107);
        let l = s.lookup(&C3_NEXT, 9, &[], &[], &[]); // c3's next turn restores its state at 8
        let id = l.entry.expect("the restore");
        let keep = saved_target(&s, id);
        assert!(s.give_back(Some(keep), &C3_NEXT, |held| 500u64.saturating_sub(held) >= 285));
        assert_eq!(ats(&s), vec![7, 8]); // c1 at 4 (moved past), then c2 (oldest)
        assert_eq!(s.counts.evicted, 2);
        assert_eq!(f.0.borrow().live, 2);
        // fits: nothing goes
        assert!(s.give_back(Some(keep), &C3_NEXT, |held| 500u64.saturating_sub(held) >= 285));
        assert_eq!(s.counts.evicted, 2);
        s.release(id);
    }

    /// Upstream: `prompt_cache_give_test.zig:57  test "kept states that
    /// cannot free enough all go but the restored one, and the slot is
    /// refused"`.
    #[test]
    fn kept_states_that_cannot_free_enough_all_go_but_the_restored_one_and_the_slot_is_refused() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        conversations(&mut f, &mut s);
        let l = s.lookup(&C3_NEXT, 9, &[], &[], &[]);
        let id = l.entry.expect("the restore");
        let keep = saved_target(&s, id);
        assert!(!s.give_back(Some(keep), &C3_NEXT, |held| 500u64.saturating_sub(held) >= 400));
        assert_eq!(1, s.entries().len());
        assert_eq!(saved_target(&s, s.entries()[0].id), keep); // its restore still finds its state
        assert_eq!(s.held(), 108);
        s.release(id); // the refused pass no longer borrows a restore state
        assert!(s.give_back(None, &C3_NEXT, |held| 500u64.saturating_sub(held) >= 400)); // nothing to keep: it goes too
        assert_eq!(0, s.entries().len());
        assert_eq!(0, f.0.borrow().live);
    }

    /// Upstream: `prompt_cache_give_test.zig:80  test "a store of `most`
    /// slots keeps no more states than that: a keep past them frees the least
    /// valuable first"`.
    #[test]
    fn a_store_of_most_slots_keeps_no_more_states_than_that() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        s.most = 2;
        conversations(&mut f, &mut s);
        assert_eq!(2, s.entries().len()); // the budget holds four, the slots two
        assert_eq!(ats(&s), vec![7, 8]);
        f.0.borrow_mut().at = 10; // the pass stands at row 10
        assert!(s.keep(&C3_NEXT, 10, std::ptr::null_mut(), &[], &[])); // a keep no lookup made room for evicts first
        assert_eq!(2, s.entries().len());
        assert_eq!(2, f.0.borrow().live);
        let _ = s.lookup(&C2, 6, &[], &[], &[]); // the pass will keep one state the store lacks: room made before it runs
        assert_eq!(1, s.entries().len());
        s.most = 0;
        assert!(!s.keep(&C2, 6, std::ptr::null_mut(), &[], &[])); // no slot at all: refused, not saved
        assert_eq!(1, s.entries().len());
    }

    /// Upstream: `prompt_cache_give_test.zig:101  test "reusing spare storage
    /// still respects the kept-state count"`.
    #[test]
    fn reusing_spare_storage_still_respects_the_kept_state_count() {
        let f = Fake::default();
        {
            let mut inner = f.0.borrow_mut();
            inner.spare_bytes = 1000;
            inner.pooled = true;
        }
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        s.most = 1;
        f.0.borrow_mut().at = 4;
        assert!(s.keep(&C1, 4, std::ptr::null_mut(), &[], &[]));
        assert_eq!(1, s.entries().len());
        f.0.borrow_mut().at = 6;
        assert!(s.keep(&C2, 6, std::ptr::null_mut(), &[], &[]));
        assert_eq!(1, s.entries().len());
        assert_eq!(1, f.0.borrow().live);
        assert_eq!(6, s.entries()[0].at);
        assert_eq!(1, s.counts.evicted);
    }
}
