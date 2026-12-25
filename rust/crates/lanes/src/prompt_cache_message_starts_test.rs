//! Message-start states: kept without displacing other states, so an edit of
//! message N resumes from N's start.
//!
//! Port of `zig/src/core/prompt_cache_message_starts_test.zig` (405 lines):
//! all 13 walks.

#[cfg(test)]
mod tests {
    use super::super::prompt_message_starts as ms;
    use crate::prompt_cache::{Entry, Rules, Store};
    use crate::prompt_cache_fake::{fresh, Fake};
    use crate::prompt_cache_reserve::Guard;
    use tensorfold_core::prompt_rules::Warm;

    type CutCase<'a> = (Rules, usize, u32, u32, &'a [u32], &'a [u32], &'a [u32]);

    const STARTS_32K: [u32; 8] =
        [1000, 5000, 9000, 13000, 17000, 21000, 25000, 29000];
    const LEN_32K: usize = 32768;
    const HISTORY_32K: u32 = 32700;

    fn metal() -> Rules {
        Rules {
            warm: Warm::On,
            chunk: 2048,
            chunk_marks: false,
            message_starts: 4,
            ..Rules::default()
        }
    }

    fn tokens(n: usize, salt: u32) -> Vec<u32> {
        (0..n).map(|i| (i as u32 * 7 + salt) % 65521).collect()
    }

    fn has(marks: &[u32], at: u32) -> bool {
        marks.contains(&at)
    }

    fn planned(marks: &[u32]) -> usize {
        STARTS_32K.iter().filter(|&&at| has(marks, at)).count()
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:29  test "cuts picks
    /// the latest starts under the history, apart from the resume point, the
    /// marks and each other"`.
    #[test]
    fn cuts_picks_the_latest_starts_under_the_history_apart_from_resume_marks_and_each_other() {
        let m = metal();
        let cases: &[CutCase<'_>] = &[
            (
                m,
                20000,
                10000,
                0,
                &[1000, 3000, 5000, 7000, 9000, 11000],
                &[],
                &[3000, 5000, 7000, 9000],
            ),
            // A start within min_gap of the history, or at or past it, is no cut.
            (
                m,
                20000,
                10000,
                0,
                &[2000, 4000, 6000, 8000, 9900, 10000],
                &[],
                &[2000, 4000, 6000, 8000],
            ),
            // Starts at or within min_gap after the resume point are dropped,
            // and none before it is reached.
            (m, 20000, 10000, 2800, &[1000, 2900, 5000], &[], &[5000]),
            (m, 20000, 10000, 3000, &[3000, 5000], &[], &[5000]),
            (m, 20000, 10000, 5000, &[1000, 3000, 5000], &[], &[]),
            // A start near a mark or a later start gives way to it.
            (m, 20000, 10000, 0, &[5000, 7000, 9000], &[7100], &[5000, 9000]),
            (m, 20000, 10000, 0, &[5000, 5100, 9000], &[], &[5100, 9000]),
            // The count limits the latest starts; zero or no starts plan none.
            (
                Rules { message_starts: 2, ..Rules::default() },
                20000,
                10000,
                0,
                &[1000, 3000, 5000, 7000],
                &[],
                &[5000, 7000],
            ),
            (
                Rules { message_starts: 0, ..Rules::default() },
                20000,
                10000,
                0,
                &[1000, 3000, 5000, 7000],
                &[],
                &[],
            ),
            (m, 20000, 10000, 0, &[], &[], &[]),
        ];
        for (rules, len, history, from, messages, marks, want) in cases {
            let got = ms::cuts(*rules, *len, *history, *from, messages, marks);
            assert_eq!(&got[..], *want);
        }
    }

    fn edited(prompt: &[u32], at: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(HISTORY_32K as usize + 100);
        out.extend_from_slice(&prompt[..HISTORY_32K as usize]);
        out[at] = out[at].wrapping_add(1);
        out.extend((0..100).map(|i| 60000 + i as u32));
        out
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:62  test "an edit
    /// inside the last tool message resumes from that message's start and
    /// equals a fresh pass"`.
    #[test]
    fn an_edit_inside_the_last_tool_message_resumes_from_that_messages_start_and_equals_a_fresh_pass() {
        let prompt = tokens(LEN_32K, 3);
        let change = edited(&prompt, 27000);
        let mut from = [0u32; 2];
        for (count, got) in [4u8, 0].into_iter().zip(from.iter_mut()) {
            let mut rules = metal();
            rules.message_starts = count;
            let f = Fake::default();
            let mut s = Store::new(f.clone(), rules, 1 << 22);
            s.message_starts = if count > 0 { STARTS_32K.to_vec() } else { Vec::new() };
            let p = s.begin_user(
                &prompt,
                HISTORY_32K,
                0,
                0,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            assert_eq!(count as usize, planned(&p.marks));
            assert!(has(&p.marks, HISTORY_32K));
            if count > 0 {
                for at in [17000u32, 21000, 25000, 29000] {
                    assert!(has(&p.marks, at));
                }
            }
            let mut f = f.clone();
            assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
            let q = s.begin_user(
                &change,
                change.len() as u32,
                0,
                0,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            *got = q.from;
            assert_eq!(fresh(&change), f.pass(&mut s, &change, &q));
        }
        assert_eq!(from[0], 25000);
        assert!(from[1] < 25000);
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:90  test "message
    /// starts fit only the budget the endpoint and fewer states leave"`.
    #[test]
    fn message_starts_fit_only_the_budget_the_endpoint_and_fewer_states_leave() {
        let prompt = tokens(LEN_32K, 5);
        let endpoint: u64 = 100 + u64::from(HISTORY_32K);
        let cases: &[(u64, usize, usize)] = &[
            (endpoint, 99, 0),
            (endpoint + 99, 99, 0),
            (endpoint + 29099, 99, 1),
            (endpoint + 29100, 99, 1),
            (endpoint + 29100 + 25100, 99, 2),
            (1 << 22, 99, 4),
            (1 << 22, 3, 2),
        ];
        for (budget, most, want) in cases {
            let f = Fake::default();
            let mut s = Store::new(f.clone(), metal(), *budget);
            s.most = *most;
            s.message_starts = STARTS_32K.to_vec();
            let p = s.begin_user(
                &prompt,
                HISTORY_32K,
                0,
                0,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            assert_eq!(*want, planned(&p.marks));
            let mut f = f.clone();
            assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
            assert!(s.held() + s.spare() <= *budget);
        }
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:119  test "message
    /// starts never displace another conversation's state"`.
    #[test]
    fn message_starts_never_displace_another_conversations_state() {
        let other = tokens(LEN_32K, 11);
        let own = tokens(LEN_32K, 13);
        let endpoint: u64 = 100 + u64::from(HISTORY_32K);
        let f = Fake::default();
        let mut s = Store::new(f.clone(), metal(), 2 * endpoint + 100);
        let o = s.begin_user(
            &other,
            HISTORY_32K,
            0,
            0,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        let mut f = f.clone();
        assert_eq!(fresh(&other), f.pass(&mut s, &other, &o));
        s.message_starts = STARTS_32K.to_vec();
        let p = s.begin_user(
            &own,
            HISTORY_32K,
            0,
            0,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(0, planned(&p.marks));
        assert_eq!(fresh(&own), f.pass(&mut s, &own, &p));
        assert!(s.held() <= s.budget());
        s.message_starts.clear();
        let again = s.begin_user(
            &other,
            HISTORY_32K,
            0,
            0,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(again.from, HISTORY_32K);
        assert_eq!(fresh(&other), f.pass(&mut s, &other, &again));
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:143  test "message
    /// starts take the room a superseded state of the same conversation
    /// leaves"`.
    #[test]
    fn message_starts_take_the_room_a_superseded_state_of_the_same_conversation_leaves() {
        let prompt = tokens(LEN_32K, 17);
        // Turns end at 8000 and 20000; the third resumes the second, so the
        // first state is superseded and its room free.
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            metal(),
            (100 + u64::from(HISTORY_32K)) + (100 + 20000) + 29100,
        );
        let mut f = f.clone();
        for history in [8000u32, 20000] {
            let slice = &prompt[..history as usize + 100];
            let p = s.begin_user(
                slice,
                history,
                0,
                0,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            assert_eq!(fresh(slice), f.pass(&mut s, slice, &p));
        }
        s.message_starts = STARTS_32K.to_vec();
        let q = s.begin_user(
            &prompt,
            HISTORY_32K,
            0,
            0,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(q.from, 20000);
        assert_eq!(q.marks, vec![29000, HISTORY_32K]);
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &q));
        assert!(s.held() + s.spare() <= s.budget());
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:165  test "raw
    /// prompts without message starts plan nothing extra"`.
    #[test]
    fn raw_prompts_without_message_starts_plan_nothing_extra() {
        let prompt = tokens(LEN_32K, 19);
        let mut plain: Option<Vec<u32>> = None;
        for starts in [&[][..], &STARTS_32K[..]] {
            let f = Fake::default();
            let mut s = Store::new(f.clone(), metal(), 1 << 22);
            s.message_starts = starts.to_vec();
            let p = s.begin_user(
                &prompt,
                HISTORY_32K,
                0,
                0,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            if starts.is_empty() {
                assert_eq!(0, planned(&p.marks));
                plain = Some(p.marks.clone());
            } else {
                assert_eq!(4, planned(&p.marks));
                assert_eq!(plain.as_ref().unwrap().len() + 4, p.marks.len());
            }
            let mut f = f.clone();
            assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
        }
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:189  test "rewind
    /// moves to the message start only when one lies within min_gap at or
    /// before it"`.
    #[test]
    fn rewind_moves_to_the_message_start_only_when_one_lies_within_min_gap_at_or_before_it() {
        let f = Fake::default();
        let cases: &[(Rules, u32, u32)] = &[
            (Rules::default(), 9004, 9004),
            (metal(), 9004, 9000),
            (metal(), 9000, 9000),
            (metal(), 9255, 9000),
            (metal(), 9256, 9256),
            (metal(), 900, 900),
            (metal(), 0, 0),
        ];
        for (rules, rewind, want) in cases {
            let mut s = Store::new(f.clone(), *rules, 1 << 20);
            s.message_starts = vec![1000, 5000, 9000, 20000];
            assert_eq!(*want, ms::rewind(&s, *rewind));
        }
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:209  test "a short
    /// last user message resumes at its start when a later request replaces
    /// what follows it"`.
    #[test]
    fn a_short_last_user_message_resumes_at_its_start_when_a_later_request_replaces_what_follows() {
        let base = tokens(32000, 23);
        let question: u32 = 31900;
        let tool3: u32 = 28000;
        let first_starts = [5000u32, 12000, 20000, tool3, question];
        let mut second = Vec::with_capacity(36000);
        second.extend_from_slice(&base[..question as usize]);
        second.extend((0..36000 - question as usize).map(|i| 40000 + i as u32));
        let second_starts =
            [5000u32, 12000, 20000, tool3, question, 32200, 35900];
        let mut from = [0u32; 2];
        for (count, got) in [4u8, 0].into_iter().zip(from.iter_mut()) {
            let mut rules = metal();
            rules.message_starts = count;
            let f = Fake::default();
            let mut s = Store::new(f.clone(), rules, 1 << 22);
            s.message_starts = first_starts.to_vec();
            let p = s.begin_user(
                &base,
                31992,
                question + 4,
                0,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            let mut f = f.clone();
            assert_eq!(fresh(&base), f.pass(&mut s, &base, &p));
            s.message_starts = second_starts.to_vec();
            let q = s.begin_user(
                &second,
                35992,
                35904,
                0,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            *got = q.from;
            assert_eq!(fresh(&second), f.pass(&mut s, &second, &q));
        }
        assert_eq!(from[0], question);
        assert!(from[1] < tool3 + 1);
    }

    fn none_needed(_: &Entry) -> bool {
        false
    }

    fn first_two_needed(e: &Entry) -> bool {
        e.tokens.first() == Some(&1000) || e.tokens.first() == Some(&1001)
    }

    /// The client asked before: its rewind prefix is among the recent lookups'.
    fn asked_before<F: crate::prompt_cache::Snapshots>(
        s: &mut Store<F>,
        prompt: &[u32],
        at: u32,
    ) {
        let n = at as usize + s.rules().lookahead as usize;
        let key = Store::<F>::shared_key(&prompt[..n]);
        s.recent_rewinds[0] = key;
    }

    fn fill_three_others(
        f: &Fake,
        s: &mut Store<Fake>,
        prompt_len: u32,
    ) {
        for i in 0..3 {
            let other = tokens(prompt_len as usize, 1000 + i as u32);
            {
                let mut inner = f.0.borrow_mut();
                inner.at = prompt_len;
                inner.sum = fresh(&other);
            }
            assert!(s.keep(&other, prompt_len, std::ptr::null_mut(), &[], &[]));
        }
        assert_eq!(s.entries().len(), 3);
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:250  test "a full
    /// guarded store makes room for the last user start beside the endpoint,
    /// so a new question resumes there"`.
    #[test]
    fn a_full_guarded_store_makes_room_for_the_last_user_start_beside_the_endpoint() {
        let prompt = tokens(4944, 3);
        let starts = [0u32, 4907];
        let history: u32 = 4939;
        let rewind_len: u32 = 4910;
        for count in [4u8, 0] {
            let mut rules = metal();
            rules.message_starts = count;
            let f = Fake::default();
            let mut s = Store::new(f.clone(), rules, 3 * (100 + u64::from(history)) + 50);
            fill_three_others(&f, &mut s, history);
            s.message_starts = if count > 0 { starts.to_vec() } else { Vec::new() };
            asked_before(&mut s, &prompt, 4907);
            s.set_reservation_guard(Some(Guard::new(none_needed)));
            let l = s.lookup_user(
                &prompt,
                prompt.len() as u32,
                history,
                rewind_len,
                history,
                &[],
                &[],
                &[],
            );
            // With message starts the user message's start is kept in a full
            // store; without them the plan is main's.
            assert!(has(&l.marks, history));
            assert_eq!(count > 0, has(&l.marks, 4907));
            assert_eq!(if count > 0 { 2 } else { 1 }, s.counts.evicted);
        }
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:290  test "the rewind
    /// state never evicts a state a queued job needs; it is trimmed instead"`.
    #[test]
    fn the_rewind_state_never_evicts_a_state_a_queued_job_needs_it_is_trimmed_instead() {
        let prompt = tokens(4944, 3);
        let starts = [0u32, 4907];
        let history: u32 = 4939;
        let f = Fake::default();
        let mut s = Store::new(f.clone(), metal(), 3 * (100 + u64::from(history)) + 50);
        fill_three_others(&f, &mut s, history);
        s.message_starts = starts.to_vec();
        asked_before(&mut s, &prompt, 4907);
        s.set_reservation_guard(Some(Guard::new(first_two_needed)));
        let l = s.lookup_user(
            &prompt,
            prompt.len() as u32,
            history,
            4910,
            history,
            &[],
            &[],
            &[],
        );
        // Only the third state may go: it makes room for the endpoint, and
        // the rewind state is trimmed.
        assert!(has(&l.marks, history));
        assert!(!has(&l.marks, 4907));
        assert_eq!(s.counts.evicted, 1);
        for e in s.entries() {
            assert!(e.tokens[0] == 1000 || e.tokens[0] == 1001);
        }
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:319  test "the rewind
    /// state never evicts another conversation's rewind state, so clients
    /// asking in turn keep theirs"`.
    #[test]
    fn the_rewind_state_never_evicts_another_conversations_rewind_state() {
        let prompt = tokens(4944, 3);
        let starts = [0u32, 4907];
        let history: u32 = 4939;
        let f = Fake::default();
        let mut s = Store::new(f.clone(), metal(), 3 * (100 + u64::from(history)) + 50);
        fill_three_others(&f, &mut s, history);
        // The two newer states are other clients' rewind states.
        for e in &mut s.entries {
            if e.tokens[0] != 1000 {
                e.rewind = true;
            }
        }
        s.message_starts = starts.to_vec();
        asked_before(&mut s, &prompt, 4907);
        s.set_reservation_guard(Some(Guard::new(none_needed)));
        let l = s.lookup_user(
            &prompt,
            prompt.len() as u32,
            history,
            4910,
            history,
            &[],
            &[],
            &[],
        );
        assert!(has(&l.marks, history));
        assert!(!has(&l.marks, 4907));
        assert_eq!(s.counts.evicted, 1);
        for e in s.entries() {
            assert!(e.rewind);
        }
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:351  test "a
    /// first-time prompt's rewind state takes only free room, so one-off
    /// conversations keep main's plan"`.
    #[test]
    fn a_first_time_prompts_rewind_state_takes_only_free_room() {
        let prompt = tokens(4944, 3);
        let starts = [0u32, 4907];
        let history: u32 = 4939;
        let f = Fake::default();
        let mut s = Store::new(f.clone(), metal(), 3 * (100 + u64::from(history)) + 50);
        fill_three_others(&f, &mut s, history);
        s.message_starts = starts.to_vec();
        s.set_reservation_guard(Some(Guard::new(none_needed)));
        let first = s.lookup_user(
            &prompt,
            prompt.len() as u32,
            history,
            4910,
            history,
            &[],
            &[],
            &[],
        );
        assert!(has(&first.marks, history));
        assert!(!has(&first.marks, 4907));
        assert_eq!(s.counts.evicted, 1);
        // Asked again: now a repeating client, so its rewind state gets room
        // beside the endpoint.
        let again = s.lookup_user(
            &prompt,
            prompt.len() as u32,
            history,
            4910,
            history,
            &[],
            &[],
            &[],
        );
        assert!(has(&again.marks, 4907));
    }

    /// Upstream: `prompt_cache_message_starts_test.zig:380  test "a client
    /// that keeps asking stays a repeat while fewer than 16 other prompts
    /// come between"`.
    #[test]
    fn a_client_that_keeps_asking_stays_a_repeat_while_fewer_than_16_others_come_between() {
        let f = Fake::default();
        let mut s = Store::new(f, metal(), 1 << 30);
        for round in 0..40u64 {
            s.active_rewind_key = 7;
            s.note_rewind();
            assert_eq!(round > 0, s.active_rewind_repeat);
            for i in 0..15u64 {
                // Many rounds of one-off prompts: the asking client moves up
                // each time.
                s.active_rewind_key = 1000 + round * 100 + i;
                s.note_rewind();
                assert!(!s.active_rewind_repeat);
            }
        }
        for i in 0..16u64 {
            s.active_rewind_key = 9000 + i;
            s.note_rewind();
        }
        s.active_rewind_key = 7;
        s.note_rewind();
        assert!(!s.active_rewind_repeat); // 16 others pushed it out
        s.active_rewind_key = 0;
        s.note_rewind();
        assert!(!s.active_rewind_repeat);
    }
}
