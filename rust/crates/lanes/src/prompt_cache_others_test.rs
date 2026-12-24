//! Which kept states go when a new one needs room: main's order with the
//! keep-others rule off, and the rule on.
//!
//! Port of `zig/src/core/prompt_cache_others_test.zig` (265 lines): all seven
//! walks, with the deterministic seeded run using the bit-exact
//! `std.Random.DefaultPrng` restatement and the exact Wyhash over the drop
//! log. The process-env `fromEnv` path is not exercised here because parallel
//! tests share the environment; `wanted` (the seventh walk) is.

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::prompt_cache::{Rules, Saved, Snapshots, Store, StoreError};
    use tensorfold_core::contract::zig_random::Random;
    use tensorfold_core::prompt_cache_note::{Heard, SINK};
    use tensorfold_core::wyhash::Wyhash;

    const PAGE_MIB: u64 = 1 << 20;

    #[derive(Default)]
    struct FamilyInner {
        session: u32,
        live: usize,
        dropped: Vec<u32>,
        /// A fixed pool of this many bytes; a dropped state's storage returns
        /// as spare (0: unlimited, no spare accounting).
        pool: u64,
        used: u64,
    }

    /// A family whose state at `at` takes `at` MiB; it writes down each state
    /// it drops as conversation `<< 16 | at`.
    #[derive(Clone, Default)]
    struct Family(Rc<RefCell<FamilyInner>>);

    impl Family {
        fn new() -> Family {
            Family::default()
        }

        fn pages(pool: u64) -> Family {
            let f = Family::default();
            f.0.borrow_mut().pool = pool;
            f
        }

        fn set_session(&self, session: u32) {
            self.0.borrow_mut().session = session;
        }

        fn dropped(&self) -> Vec<u32> {
            self.0.borrow().dropped.clone()
        }

        fn live(&self) -> usize {
            self.0.borrow().live
        }

        fn used(&self) -> u64 {
            self.0.borrow().used
        }

        fn bytes_at(at: u32) -> u64 {
            (at as u64) << 20
        }
    }

    impl Snapshots for Family {
        fn bytes(&self, at: u32) -> u64 {
            Self::bytes_at(at)
        }

        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<Saved, StoreError> {
            let mut f = self.0.borrow_mut();
            let bytes = Self::bytes_at(at);
            if f.pool > 0 && f.pool - f.used < bytes {
                return Err(StoreError::CopyFailed);
            }
            let st = (f.session << 16) | at;
            f.live += 1;
            if f.pool > 0 {
                f.used += bytes;
            }
            Ok(Box::new(st))
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }

        fn drop_saved(&mut self, saved: Saved) {
            let st = *saved.downcast_ref::<u32>().expect("the family's state");
            let at = st & 0xffff;
            let mut f = self.0.borrow_mut();
            f.dropped.push(st);
            if f.pool > 0 {
                f.used -= Self::bytes_at(at);
            }
            f.live -= 1;
        }

        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }

        fn spare(&mut self) -> u64 {
            let f = self.0.borrow();
            if f.pool > 0 { f.pool - f.used } else { 0 }
        }

        fn has_spare(&self) -> bool {
            self.0.borrow().pool > 0
        }

        fn has_reuses(&self) -> bool {
            self.0.borrow().pool > 0
        }

        fn reuses(&mut self, at: u32) -> bool {
            let f = self.0.borrow();
            f.pool > 0 && f.pool - f.used >= Self::bytes_at(at)
        }
    }

    /// Conversation `id`'s first `len` tokens (a later turn's prompt extends
    /// an earlier one's).
    fn talk(id: u32, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| id.wrapping_mul(10_000).wrapping_add(i as u32))
            .collect()
    }

    /// One request of conversation `id`: begin (restore and room), then a
    /// keep at each planned mark, as a pass does.
    fn turn(f: &Family, s: &mut Store<Family>, id: u32, len: usize) {
        let prompt = talk(id, len);
        f.set_session(id);
        let p = s.begin(
            &prompt,
            (len - 2) as u32,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        for m in p.marks {
            s.keep(&prompt, m, std::ptr::null_mut(), &[], &[]);
        }
    }

    /// `turn` through lookup and resumed, the lane host's path: the restored
    /// entry is borrowed while room is made.
    fn served(f: &Family, s: &mut Store<Family>, id: u32, len: usize) {
        let prompt = talk(id, len);
        f.set_session(id);
        let l = s.lookup(&prompt, (len - 2) as u32, &[], &[], &[]);
        if let Some(e) = l.entry {
            s.resumed(e, &prompt, true);
        }
        for m in l.marks {
            s.keep(&prompt, m, std::ptr::null_mut(), &[], &[]);
        }
    }

    fn sum_held(s: &Store<Family>) -> u64 {
        s.entries().iter().map(|e| e.bytes).sum()
    }

    fn rules() -> Rules {
        Rules { min_prompt: 0, ..Rules::default() }
    }

    struct SinkGuard;

    impl Drop for SinkGuard {
        fn drop(&mut self) {
            SINK.with(|s| *s.borrow_mut() = None);
        }
    }

    fn listen() -> (Rc<RefCell<Heard>>, SinkGuard) {
        let heard = Rc::new(RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        (heard, SinkGuard)
    }

    /// "keep others: off, a scripted run of three conversations evicts in
    /// main's order" (`prompt_cache_others_test.zig:92`).
    #[test]
    fn off_a_scripted_run_of_three_conversations_evicts_in_mains_order() {
        let f = Family::new();
        let mut s = Store::new(f.clone(), rules(), 100 * PAGE_MIB);
        turn(&f, &mut s, 1, 30); // A keeps 28 MiB
        turn(&f, &mut s, 2, 40); // B 38
        turn(&f, &mut s, 3, 25); // C 23: 89 held
        turn(&f, &mut s, 1, 34); // A's 32 replaces its 28
        turn(&f, &mut s, 4, 60); // D's 58 pushes others out
        served(&f, &mut s, 2, 45); // B again, through lookup
        turn(&f, &mut s, 1, 50); // A's 48
        // A's lookup makes room while its own 28 is borrowed, so B's 38 goes
        // first; D takes A's 28 (superseded), then C.
        assert_eq!(
            f.dropped(),
            vec![2 << 16 | 38, 1 << 16 | 28, 3 << 16 | 23, 1 << 16 | 32, 4 << 16 | 58]
        );
        assert_eq!(s.entries().len(), 2);
        assert_eq!(s.counts.evicted, 5);
        assert_eq!(s.counts.refused, 0);
        assert_eq!(s.held(), (43 + 48) * PAGE_MIB);
        assert_eq!(sum_held(&s), s.held());
        assert_eq!(s.entries().len(), f.live());
    }

    /// "keep others: off, a seeded run of 400 turns drops states in main's
    /// order" (`prompt_cache_others_test.zig:117`).
    #[test]
    fn off_a_seeded_run_of_400_turns_drops_states_in_mains_order() {
        let f = Family::new();
        let mut s = Store::new(f.clone(), rules(), 160 * PAGE_MIB);
        s.most = 5;
        let mut r = Random::new(2346);
        let mut lens = [0usize; 8];
        let mut ids: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        for _ in 0..400 {
            let k = r.uint_less_than_usize(lens.len());
            if lens[k] == 0 || r.uint_less_than_u32(12) == 0 {
                // A new conversation in this seat.
                ids[k] += 8;
                lens[k] = 8 + r.uint_less_than_usize(40);
            } else {
                lens[k] += 2 + r.uint_less_than_usize(30);
            }
            if lens[k] > 400 {
                lens[k] = 8;
            }
            if r.boolean() {
                turn(&f, &mut s, ids[k], lens[k]);
            } else {
                served(&f, &mut s, ids[k], lens[k]);
            }
        }
        let dropped = f.dropped();
        assert_eq!(dropped.len(), 246);
        let mut h = Wyhash::init(0);
        for v in &dropped {
            h.update(&v.to_ne_bytes());
        }
        assert_eq!(h.final_(), 1744666703333870265);
        assert_eq!(s.counts.evicted, 246);
        assert_eq!(s.counts.refused, 153);
        assert_eq!(s.counts.kept, 247);
        assert_eq!(s.counts.hits, 74);
        assert_eq!(s.held(), 146 * PAGE_MIB);
        assert_eq!(sum_held(&s), s.held());
        assert_eq!(s.entries().len(), f.live());
    }

    /// A, B and C keep 28, 38 and 23 MiB of a 100 MiB budget: 89 held,
    /// 11 free.
    fn three(f: &Family, s: &mut Store<Family>) {
        turn(f, s, 1, 30);
        turn(f, s, 2, 40);
        turn(f, s, 3, 25);
    }

    /// Whether `three`'s states all stay: nothing dropped, 89 MiB held, and
    /// each still resumes its conversation.
    fn survivors(f: &Family, s: &Store<Family>) -> bool {
        if !f.dropped().is_empty() || s.entries().len() != 3 || f.live() != 3 || s.held() != 89 * PAGE_MIB {
            return false;
        }
        for (id, at) in [(1u32, 28u32), (2, 38), (3, 23)] {
            let prompt = talk(id, 60);
            let Some(e) = s.find(&prompt, &[], &[]) else {
                return false;
            };
            if s.entry(e).at != at {
                return false;
            }
        }
        true
    }

    /// "keep others: on, a state that fits only by evicting another
    /// conversation's is refused, once, and all stay"
    /// (`prompt_cache_others_test.zig:168`).
    #[test]
    fn on_a_state_that_fits_only_by_evicting_another_conversations_is_refused_once_and_all_stay() {
        let f = Family::new();
        let mut s = Store::new(f.clone(), rules(), 100 * PAGE_MIB);
        assert!(!s.keep_others); // off unless the host sets it
        s.set_keep_others(true);
        three(&f, &mut s);
        let (heard, _guard) = listen();
        turn(&f, &mut s, 1, 50); // A's 48 fits only with B's or C's room: its own 28 is not enough
        assert!(survivors(&f, &s));
        assert_eq!(
            heard.borrow().text(),
            "kept nothing at 48 tokens: 48 MiB does not fit beside 3 kept states; 11 MiB of the 100 MiB budget free (TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=1)\n"
        );
        served(&f, &mut s, 4, 60); // a new conversation through the lane host's path: its lookup evicts nothing either
        assert!(survivors(&f, &s));
        assert_eq!(heard.borrow().text().matches("does not fit beside").count(), 2);
        assert!(heard.borrow().text().contains("kept nothing at 58 tokens: 58 MiB does not fit"));
        s.most = 3; // 5 MiB fits the budget, but only in another conversation's slot
        turn(&f, &mut s, 5, 7);
        assert!(survivors(&f, &s));
        assert_eq!(s.counts.refused, 3);
        assert_eq!(s.counts.evicted, 0);
        assert_eq!(s.counts.kept, 3);
    }

    /// "keep others: on, a conversation's longer state still replaces its own
    /// older one, on both paths" (`prompt_cache_others_test.zig:197`).
    #[test]
    fn on_a_conversations_longer_state_still_replaces_its_own_older_one_on_both_paths() {
        let f = Family::new();
        let mut s = Store::new(f.clone(), rules(), 100 * PAGE_MIB);
        s.set_keep_others(true);
        three(&f, &mut s);
        turn(&f, &mut s, 1, 34); // A's 32 in place of its 28: 93 held
        assert_eq!(f.dropped(), vec![1 << 16 | 28]);
        served(&f, &mut s, 2, 45); // B's 43 in place of its 38, its 38 borrowed while the lookup made room
        assert_eq!(f.dropped(), vec![1 << 16 | 28, 2 << 16 | 38]);
        for (id, at) in [(1u32, 32u32), (2, 43), (3, 23)] {
            let prompt = talk(id, 60);
            let e = s.find(&prompt, &[], &[]).expect("the survivor");
            assert_eq!(s.entry(e).at, at);
        }
        assert_eq!(s.held(), 98 * PAGE_MIB);
        assert_eq!(s.counts.refused, 0);
    }

    /// "keep others: on, a pool family's spare pages take its own replacement,
    /// and free bytes add up throughout" (`prompt_cache_others_test.zig:217`).
    #[test]
    fn on_a_pool_familys_spare_pages_take_its_own_replacement_and_free_bytes_add_up() {
        let f = Family::pages(100 * PAGE_MIB);
        let mut s = Store::new(f.clone(), rules(), 100 * PAGE_MIB);
        s.set_keep_others(true);
        three(&f, &mut s);
        for _ in 0..2 {
            // before and after a refusal: 89 held, 11 spare, nothing else free
            assert_eq!(s.held(), 89 * PAGE_MIB);
            assert_eq!(sum_held(&s), s.held());
            assert_eq!(f.used(), s.held());
            assert_eq!(s.spare(), 11 * PAGE_MIB);
            assert_eq!(s.room(), 0);
            turn(&f, &mut s, 1, 50);
        }
        assert_eq!(s.counts.refused, 2);
        assert!(f.dropped().is_empty());
        turn(&f, &mut s, 1, 34); // A's 28 goes back to the pool, and its 32 reuses the spare pages
        assert_eq!(f.dropped(), vec![1 << 16 | 28]);
        assert_eq!(s.held(), 93 * PAGE_MIB);
        assert_eq!(sum_held(&s), s.held());
        assert_eq!(f.used(), s.held());
        assert_eq!(s.spare(), 7 * PAGE_MIB);
        assert_eq!(s.budget(), s.held() + s.spare() + s.room());
        assert_eq!(s.counts.refused, 2);
    }

    /// "keep others: the control, with the rule off the same request loses a
    /// survivor" (`prompt_cache_others_test.zig:247`).
    #[test]
    fn the_control_with_the_rule_off_the_same_request_loses_a_survivor() {
        let f = Family::new();
        let mut s = Store::new(f.clone(), rules(), 100 * PAGE_MIB);
        three(&f, &mut s);
        assert!(survivors(&f, &s));
        turn(&f, &mut s, 1, 50);
        assert!(!survivors(&f, &s));
        // B's: A's own 28 is borrowed while it makes room
        assert_eq!(f.dropped(), vec![2 << 16 | 38]);
    }

    /// "keep others: only exactly 1 turns the rule on"
    /// (`prompt_cache_others_test.zig:262`).
    #[test]
    fn only_exactly_1_turns_the_rule_on() {
        assert!(crate::prompt_cache_others::wanted(Some("1")));
        for raw in [None, Some(""), Some("0"), Some("true"), Some("on"), Some(" 1"), Some("1 "), Some("01")] {
            assert!(!crate::prompt_cache_others::wanted(raw), "{raw:?}");
        }
    }
}