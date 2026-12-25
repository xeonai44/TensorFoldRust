//! The bounded ladder of intermediate checkpoints: planned, admitted beside
//! the endpoint, resumed when compacted.
//!
//! Port of `zig/src/core/prompt_cache_intermediate_test.zig` (208 lines):
//! walks 1-6 and 8 are here; walk 7 ("a superseded ladder checkpoint goes
//! after other redundant copies but before any conversation's newest state",
//! upstream line 160) is mirrored inline in `prompt_cache_policy.rs`.

#[cfg(test)]
mod tests {
    use super::super::prompt_intermediate as im;
    use crate::prompt_cache::{Plan, Rules, Store};
    use crate::prompt_cache_fake::{fresh, Fake};
    use crate::prompt_cache_reserve::{Guard, Room};
    use std::sync::Arc;

    type CutCase<'a> = (Rules, usize, u32, u32, &'a [u32], &'a [u32]);

    fn ladder() -> Rules {
        Rules { chunk: 2048, intermediate: 8192, intermediate_most: 4, ..Rules::default() }
    }

    /// Upstream: `prompt_cache_intermediate_test.zig:10  test "ladder takes
    /// the largest powers-of-two positions under the history"`.
    #[test]
    fn ladder_takes_the_largest_powers_of_two_positions_under_the_history() {
        let l = ladder();
        let cases: &[CutCase<'_>] = &[
            (l, 160 * 1024, 160 * 1024 - 8, 0, &[], &[32768, 65536, 131072]),
            (l, 40 * 1024, 40 * 1024, 0, &[], &[32768]),
            // An existing mark and the resume point drop their positions; a
            // short prompt or the default rules plan none.
            (l, 40 * 1024, 40 * 1024, 0, &[32768], &[]),
            (l, 40 * 1024, 40 * 1024, 32768, &[], &[]),
            (l, 40 * 1024, 40 * 1024, 0, &[40000], &[32768]),
            (l, 8192, 8192, 0, &[], &[]),
            (Rules { chunk: 2048, ..Rules::default() }, 160 * 1024, 160 * 1024, 0, &[], &[]),
        ];
        for (rules, prompt, history, from, marks, want) in cases {
            let got = im::cuts(*rules, *prompt, *history, *from, marks);
            assert_eq!(&got[..], *want);
        }
    }

    fn tokens(n: usize) -> Vec<u32> {
        (0..n).map(|i| (i % 65521) as u32).collect()
    }

    /// Upstream: `prompt_cache_intermediate_test.zig:29  test "a compacted
    /// long history resumes its longest ladder checkpoint exactly"`.
    #[test]
    fn a_compacted_long_history_resumes_its_longest_ladder_checkpoint_exactly() {
        let prompt = tokens(160 * 1024);
        let f = Fake::default();
        let mut s = Store::new(f.clone(), ladder(), 1 << 20);
        let history = (prompt.len() - 8) as u32;
        let p = s.begin_user(&prompt, history, 0, 0, &[4096], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, vec![4096, 32768, 65536, 131072, history]);
        let mut f = f.clone();
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
        let mut compacted = prompt[..120 * 1024].to_vec();
        for t in &mut compacted[100 * 1024..] {
            *t = (*t + 1) % 65521;
        }
        let q = s.begin_user(
            &compacted,
            (compacted.len() - 8) as u32,
            0,
            0,
            &[4096],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(q.from, 65536);
        assert_eq!(fresh(&compacted), f.pass(&mut s, &compacted, &q));
        assert_eq!(s.counts.hits, 1);
    }

    /// Upstream: `prompt_cache_intermediate_test.zig:51  test "without the
    /// ladder a compacted long history resumes only its shared cut"`.
    #[test]
    fn without_the_ladder_a_compacted_long_history_resumes_only_its_shared_cut() {
        let prompt = tokens(160 * 1024);
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { chunk: 2048, ..Rules::default() },
            1 << 20,
        );
        let history = (prompt.len() - 8) as u32;
        let p = s.begin_user(&prompt, history, 0, 0, &[4096], &[], std::ptr::null_mut(), &[]);
        let mut f = f.clone();
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
        let mut compacted = prompt[..120 * 1024].to_vec();
        for t in &mut compacted[100 * 1024..] {
            *t = (*t + 1) % 65521;
        }
        let q = s.begin_user(
            &compacted,
            (compacted.len() - 8) as u32,
            0,
            0,
            &[4096],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(q.from, 4096);
    }

    /// Upstream: `prompt_cache_intermediate_test.zig:70  test "ladder
    /// checkpoints stay across an append turn and are evictable"`.
    #[test]
    fn ladder_checkpoints_stay_across_an_append_turn_and_are_evictable() {
        let prompt = tokens(160 * 1024);
        let f = Fake::default();
        let mut s = Store::new(f.clone(), ladder(), 1 << 20);
        let p = s.begin_user(
            &prompt,
            (prompt.len() - 8) as u32,
            0,
            0,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        let mut f = f.clone();
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
        let rung = s.entries().iter().find(|e| e.at == 65536).expect("the ladder rung");
        assert!(rung.intermediate);
        // The next turn extends the prompt; the checkpoint is not superseded
        // by the later state.
        let mut grown = prompt.clone();
        grown.extend((0..(200 * 1024 - prompt.len())).map(|i| (i % 7) as u32));
        let q = s.begin_user(
            &grown,
            (grown.len() - 8) as u32,
            0,
            0,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(q.from, (prompt.len() - 8) as u32);
        assert_eq!(fresh(&grown), f.pass(&mut s, &grown, &q));
        let mut compacted = grown[..120 * 1024].to_vec();
        for t in &mut compacted[100 * 1024..] {
            *t = (*t + 1) % 7;
        }
        let r = s.begin_user(
            &compacted,
            (compacted.len() - 8) as u32,
            0,
            0,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(r.from, 65536);
        assert_eq!(fresh(&compacted), f.pass(&mut s, &compacted, &r));
        // Under pressure the same checkpoint is no immortal state: evicting
        // picks it once better victims are gone.
        let mut picked = false;
        while !s.entries().is_empty() {
            let Some(victim) = s.victim_but(None, &grown, grown.len() as u32) else {
                break;
            };
            picked |= s.entries()[victim].intermediate;
            s.remove(victim);
        }
        assert!(picked);
    }

    /// Upstream: `prompt_cache_intermediate_test.zig:108  test "ladder
    /// admission keeps the endpoint ahead of the checkpoints"`.
    #[test]
    fn ladder_admission_keeps_the_endpoint_ahead_of_the_checkpoints() {
        let prompt = vec![5u32; 160 * 1024];
        let history = (prompt.len() - 8) as u32;
        let endpoint: u64 = 100 + u64::from(history);
        let l = ladder();
        for budget in [0u64, endpoint - 1, endpoint, endpoint + 100 + 32768, 1 << 20] {
            for slots in [1usize, 2, 3, 6] {
                let f = Fake::default();
                let mut s = Store::new(f.clone(), l, budget);
                s.most = slots;
                let p = s.begin_user(
                    &prompt,
                    history,
                    0,
                    0,
                    &[],
                    &[],
                    std::ptr::null_mut(),
                    &[],
                );
                let rungs = p.marks.iter().any(|&m| im::is(l, prompt.len(), m));
                assert_eq!(
                    budget >= endpoint && slots >= 1,
                    p.marks.contains(&history)
                );
                assert_eq!(
                    budget >= endpoint + 100 + 32768 && slots >= 2,
                    rungs
                );
                let mut f = f.clone();
                assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
                assert!(s.held() + s.spare() <= budget);
                assert!(s.entries().len() <= slots);
            }
        }
    }

    /// Upstream: `prompt_cache_intermediate_test.zig:134  test "a short
    /// prompt or a cache-off store plans no ladder"`.
    #[test]
    fn a_short_prompt_or_a_cache_off_store_plans_no_ladder() {
        let prompt = vec![7u32; 8000];
        for rules in [ladder(), Rules { chunk: 2048, ..Rules::default() }] {
            let f = Fake::default();
            let mut s = Store::new(f.clone(), rules, 1 << 20);
            let p = s.begin_user(
                &prompt,
                7992,
                16,
                7992,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            for &m in &p.marks {
                assert!(!im::is(rules, prompt.len(), m));
            }
            let mut f = f.clone();
            assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
        }
    }

    /// Upstream: `prompt_cache_intermediate_test.zig:187  test "ladder
    /// checkpoints fit only in the room the endpoint, the rewind state and
    /// other passes' promises leave"`.
    #[test]
    fn ladder_checkpoints_fit_only_in_the_room_the_endpoint_the_rewind_state_and_promises_leave() {
        let prompt = tokens(160 * 1024);
        let history = (prompt.len() - 8) as u32;
        let rewind = history - 4096;
        let f = Fake::default();
        let mut s = Store::new(f, ladder(), 1 << 20);
        let open = s.lookup_rewind(&prompt, history, rewind, &[], &[], &[]);
        assert_eq!(open.marks, vec![32768, 65536, 131072, rewind, history]);
        // Other admitted passes hold all but the endpoint's and the rewind
        // state's bytes, and a little more.
        let left = (100 + u64::from(history)) + (100 + u64::from(rewind)) + 1000;
        s.set_reservation_guard(Some(Guard {
            needed: Arc::new(|_| false),
            exact: false,
            promised: Room { bytes: s.budget() - left, slots: 0 },
            promise: None,
        }));
        let tight = s.lookup_rewind(&prompt, history, rewind, &[], &[], &[]);
        assert_eq!(tight.marks, vec![rewind, history]);
        assert_eq!(s.counts.trimmed, 3);
    }

    // Keep `Plan` imported for parity with the upstream test's pass plans.
    #[allow(dead_code)]
    fn _plan() -> Plan {
        Plan::default()
    }
}
