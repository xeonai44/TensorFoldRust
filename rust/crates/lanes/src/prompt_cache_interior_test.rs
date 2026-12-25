//! Long documents and a new question in the same last user message reuse an
//! interior cold cut.
//!
//! Port of `zig/src/core/prompt_cache_interior_test.zig` (250 lines): all 11
//! walks.

#[cfg(test)]
mod tests {
    use super::super::prompt_interior as interior;
    use crate::prompt_cache::{Plan, Rules, Store};
    use crate::prompt_cache_fake::{fresh, Fake};

    fn seq_tokens(n: usize) -> Vec<u32> {
        (0..n).map(|i| (i % 65521) as u32).collect()
    }

    /// Upstream: `prompt_cache_interior_test.zig:7  test "same document and a
    /// new question resume an interior cold cut exactly"`.
    #[test]
    fn same_document_and_a_new_question_resume_an_interior_cold_cut_exactly() {
        let prompt = seq_tokens(128 * 1024 + 64);
        let question = prompt.len() - 512;
        for rules in [
            Rules { chunk: 2048, warm: tensorfold_core::prompt_rules::Warm::On, ..Rules::default() },
            Rules { grid: 2048, planned: true, lookahead: 1, ..Rules::default() },
        ] {
            let f = Fake::default();
            let mut store = Store::new(f.clone(), rules, 1 << 24);
            let p = store.begin_user(
                &prompt,
                (prompt.len() - 8) as u32,
                16,
                (prompt.len() - 8) as u32,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            let mut f = f.clone();
            assert_eq!(fresh(&prompt), f.pass(&mut store, &prompt, &p));
            let mut followup = prompt.clone();
            followup[question] += 1;
            let q = store.begin_user(
                &followup,
                (followup.len() - 8) as u32,
                16,
                (followup.len() - 8) as u32,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            assert_eq!(
                q.from,
                126 * 1024 + if rules.planned { 0 } else { 16 }
            );
            assert_eq!(store.counts.hits, 1);
            assert_eq!(fresh(&followup), f.pass(&mut store, &followup, &q));
            assert!(store.held() + store.spare() <= store.budget());
        }
    }

    /// Upstream: `prompt_cache_interior_test.zig:33  test "interior cut is
    /// latest cold cut after existing marks, starts and decoded edges"`.
    #[test]
    fn interior_cut_is_latest_cold_cut_after_existing_marks_starts_and_decoded_edges() {
        let end: u32 = 13000;
        let limit = end - interior::QUESTION_TOKENS;
        let r = Rules { chunk: 2048, ..Rules::default() };
        assert_eq!(
            10240,
            interior::cut(r, end as usize + 8, 0, end, 16, &[], &[], &[])
        );
        // A turn boundary is already a cold cut, even off the zero-anchored grid.
        assert_eq!(
            limit,
            interior::cut(r, end as usize + 8, 0, end, 16, &[limit], &[], &[])
        );
        // Existing marks restart chunks, as do canonical decoded span edges.
        assert_eq!(
            10900,
            interior::cut(
                r,
                end as usize + 8,
                0,
                end,
                16,
                &[],
                &[[8500, 10900]],
                &[]
            )
        );
        assert_eq!(
            10924,
            interior::cut(
                r,
                end as usize + 8,
                0,
                end,
                16,
                &[],
                &[],
                &[16, 8876, end]
            )
        );
        // CUDA's pass owns its cuts and ignores request starts.
        assert_eq!(
            10240,
            interior::cut(
                Rules { chunk: 2048, chunk_starts: false, ..Rules::default() },
                end as usize + 8,
                0,
                end,
                16,
                &[limit],
                &[],
                &[]
            )
        );
        assert_eq!(
            10240,
            interior::cut(
                Rules { planned: true, grid: 2048, ..Rules::default() },
                end as usize + 8,
                0,
                end,
                16,
                &[],
                &[],
                &[]
            )
        );
        assert_eq!(
            limit - 1,
            interior::cut(
                Rules { planned: true, lookahead: 1, ..Rules::default() },
                end as usize + 8,
                0,
                end,
                16,
                &[limit - 1, limit, limit + 1],
                &[],
                &[]
            )
        );
    }

    /// Upstream: `prompt_cache_interior_test.zig:49  test "interior cut
    /// refuses short, unknown, exhausted and unavailable cold geometry"`.
    #[test]
    fn interior_cut_refuses_short_unknown_exhausted_and_unavailable_cold_geometry() {
        let r = Rules { chunk: 2048, ..Rules::default() };
        assert_eq!(0, interior::cut(r, 13008, 0, 13000, 0, &[], &[], &[]));
        assert_eq!(0, interior::cut(r, 13008, 0, 13000, 5000, &[], &[], &[]));
        assert_eq!(0, interior::cut(r, 13008, 0, 13009, 16, &[], &[], &[]));
        assert_eq!(0, interior::cut(r, 13008, 12000, 13000, 16, &[], &[], &[]));
        assert_eq!(
            0,
            interior::cut(Rules::default(), 13008, 0, 13000, 16, &[], &[], &[])
        );
        assert_eq!(
            0,
            interior::cut(
                Rules { planned: true, ..Rules::default() },
                13008,
                0,
                13000,
                16,
                &[],
                &[],
                &[]
            )
        );
    }

    /// Upstream: `prompt_cache_interior_test.zig:59  test "interior copy is
    /// skipped unless endpoint, rewind and every required mark fit together"`.
    #[test]
    fn interior_copy_is_skipped_unless_endpoint_rewind_and_every_required_mark_fit_together() {
        let prompt = vec![7u32; 13008];
        let r = Rules { chunk: 2048, min_prompt: 0, ..Rules::default() };
        let at: u32 = 10256; // ordinary rewind at 16 restarts the cold chunks
        let all: u64 = 100 + 13000 + 100 + 16 + 100 + u64::from(at);
        for budget in [0u64, 13100, all - 1, all, all + 1] {
            for slots in [0usize, 1, 2, 3, 4] {
                let f = Fake::default();
                let mut s = Store::new(f.clone(), r, budget);
                s.most = slots;
                let p = s.begin_user(
                    &prompt,
                    13000,
                    16,
                    13000,
                    &[],
                    &[],
                    std::ptr::null_mut(),
                    &[],
                );
                let extra = p.marks.contains(&at);
                assert_eq!(budget >= all && slots >= 3, extra);
                let mut f = f.clone();
                assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
                assert!(s.held() + s.spare() <= budget);
                assert!(s.entries().len() <= slots);
                if extra {
                    assert_eq!(3, s.entries().len());
                }
            }
        }
    }

    /// Upstream: `prompt_cache_interior_test.zig:84  test "short messages
    /// retain only the ordinary endpoint and rewind states"`.
    #[test]
    fn short_messages_retain_only_the_ordinary_endpoint_and_rewind_states() {
        let prompt = vec![3u32; interior::MIN_MESSAGE_TOKENS as usize + 15];
        let f = Fake::default();
        let mut s = Store::new(
            f,
            Rules { chunk: 2048, min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        let len = prompt.len();
        let p = s.begin_user(
            &prompt,
            (len - 1) as u32,
            16,
            (len - 1) as u32,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(p.marks, vec![16, (len - 1) as u32]);
    }

    // A chunk-sensitive integer backend: splitting even one cold chunk changes
    // its observable state.
    fn chunk_pass(
        f: &Fake,
        store: Option<&mut Store<Fake>>,
        prompt: &[u32],
        plan: &Plan,
        step: u32,
    ) -> usize {
        if plan.from == 0 {
            let mut inner = f.0.borrow_mut();
            inner.at = 0;
            inner.sum = 0;
        }
        let mut calls: usize = 0;
        let mut store = store;
        loop {
            let begin_at = f.0.borrow().at;
            if begin_at as usize >= prompt.len() {
                break;
            }
            let mut stop = prompt.len().min(begin_at as usize + step as usize) as u32;
            for &m in &plan.marks {
                if m > begin_at && m < stop {
                    stop = m;
                }
            }
            {
                let mut inner = f.0.borrow_mut();
                for &t in &prompt[begin_at as usize..stop as usize] {
                    inner.sum = inner.sum.wrapping_mul(31).wrapping_add(u64::from(t));
                }
                inner.sum ^= u64::from(stop - begin_at).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                inner.at = stop;
            }
            calls += 1;
            if let Some(s) = store.as_deref_mut()
                && plan.marks.contains(&stop)
            {
                assert!(s.keep(prompt, stop, std::ptr::null_mut(), &[], &[]));
            }
        }
        calls
    }

    /// Upstream: `prompt_cache_interior_test.zig:121  test "interior keeps
    /// add no cold chunk and resume a chunk-sensitive backend bit for bit"`.
    #[test]
    fn interior_keeps_add_no_cold_chunk_and_resume_a_chunk_sensitive_backend_bit_for_bit() {
        let prompt: Vec<u32> =
            (0..(128 * 1024 + 64)).map(|i| (i % 101) as u32).collect();
        for rules in [
            Rules { chunk: 1536, chunk_starts: false, lookahead: 1, ..Rules::default() },
            Rules { chunk: 2048, ..Rules::default() },
            Rules { planned: true, grid: 2048, lookahead: 1, ..Rules::default() },
        ] {
            let f = Fake::default();
            let mut s = Store::new(f.clone(), rules, 1 << 24);
            let end: u32 = (prompt.len() - 8) as u32;
            let p = s.begin_user(
                &prompt,
                end,
                16,
                end,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            let at = interior::cut(rules, prompt.len(), 0, end, 16, &[], &[], &p.marks);
            let mut ordinary: Vec<u32> = p.marks.iter().copied().filter(|&m| m != at).collect();
            let cold = Fake::default();
            let step = if rules.planned { rules.grid } else { rules.chunk };
            let cold_plan = Plan { from: 0, marks: ordinary.clone(), ..Plan::default() };
            let cold_calls = chunk_pass(&cold, None, &prompt, &cold_plan, step);
            let f = f.clone();
            let kept_calls = chunk_pass(&f, Some(&mut s), &prompt, &p, step);
            assert_eq!(cold_calls, kept_calls);
            assert_eq!(cold.0.borrow().sum, f.0.borrow().sum);
            let mut edited = prompt.clone();
            let tail = edited.len() - 512;
            edited[tail] += 1;
            let q = s.begin_user(
                &edited,
                end,
                16,
                end,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            assert_eq!(at, q.from);
            _ = chunk_pass(&f, Some(&mut s), &edited, &q, step);
            // The existing stable-prefix policy may add a later mark on this
            // lookup. Match that ordinary policy.
            ordinary.extend_from_slice(&q.marks);
            let edited_plan =
                Plan { from: 0, marks: ordinary, ..Plan::default() };
            _ = chunk_pass(&cold, None, &edited, &edited_plan, step);
            assert_eq!(cold.0.borrow().sum, f.0.borrow().sum);
        }
    }

    /// Upstream: `prompt_cache_interior_test.zig:158  test "interior cut for a
    /// tap bank uses only guaranteed request chunk starts"`.
    #[test]
    fn interior_cut_for_a_tap_bank_uses_only_guaranteed_request_chunk_starts() {
        let r = Rules { chunk: 2048, chunk_marks: false, ..Rules::default() };
        let starts = [2048u32, 4096, 6144, 8192, 10240, 12288];
        assert_eq!(
            10240,
            interior::cut(
                r,
                13008,
                0,
                13000,
                16,
                &starts,
                &[],
                &[16, 9000, 13000]
            )
        );
        // No metadata: guessing whether the bank will allocate could introduce
        // a new cold split.
        assert_eq!(
            0,
            interior::cut(
                r,
                13008,
                0,
                13000,
                16,
                &[],
                &[],
                &[16, 9000, 13000]
            )
        );
    }

    /// Upstream: `prompt_cache_interior_test.zig:166  test "interior budget
    /// includes outstanding foreign borrows, but ordinary eviction still frees
    /// old states"`.
    #[test]
    fn interior_budget_includes_outstanding_foreign_borrows_but_ordinary_eviction_still_frees_old_states()
    {
        let prompt = vec![7u32; 13008];
        let other = vec![9u32; 1008];
        for borrowed in [false, true] {
            let f = Fake::default();
            let mut s = Store::new(
                f.clone(),
                Rules { chunk: 2048, min_prompt: 0, ..Rules::default() },
                23572,
            );
            {
                let mut inner = f.0.borrow_mut();
                inner.at = 1000;
            }
            assert!(s.keep(&other, 1000, std::ptr::null_mut(), &[], &[]));
            let held_id = s.entries()[0].id;
            if borrowed {
                s.entries[0].borrowers = 1;
            }
            let p = s.begin_user(
                &prompt,
                13000,
                16,
                13000,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            assert_eq!(!borrowed, p.marks.contains(&10256));
            let mut f = f.clone();
            assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
            assert!(s.held() + s.spare() <= s.budget());
            if borrowed {
                assert_eq!(1, s.entry(held_id).borrowers);
                s.release(held_id);
            } else {
                assert_eq!(1, s.counts.evicted);
            }
        }
    }

    /// Upstream: `prompt_cache_interior_test.zig:194  test "interior copies
    /// share the existing spare-buffer budget without exceeding it"`.
    #[test]
    fn interior_copies_share_the_existing_spare_buffer_budget_without_exceeding_it() {
        let prompt = vec![7u32; 13008];
        let f = Fake::default();
        {
            let mut inner = f.0.borrow_mut();
            inner.pooled = true;
            inner.spare_bytes = 23572;
        }
        let mut s = Store::new(
            f.clone(),
            Rules { chunk: 2048, min_prompt: 0, ..Rules::default() },
            23572,
        );
        let p = s.begin_user(
            &prompt,
            13000,
            16,
            13000,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(p.marks, vec![16, 10256, 13000]);
        let mut f = f.clone();
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
        assert_eq!(3, s.entries().len());
        assert!(s.held() + s.spare() <= s.budget());
    }

    /// Upstream: `prompt_cache_interior_test.zig:210  test "interior snapshot
    /// keys retain lookahead and canonical decoded arithmetic"`.
    #[test]
    fn interior_snapshot_keys_retain_lookahead_and_canonical_decoded_arithmetic() {
        let prompt = vec![7u32; 13008];
        let f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { chunk: 2048, lookahead: 1, min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        let p = s.begin_user(
            &prompt,
            13000,
            16,
            13000,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        let mut f = f.clone();
        assert_eq!(fresh(&prompt), f.pass(&mut s, &prompt, &p));
        let at = p.marks[1];
        let mut edited = prompt.clone();
        edited[at as usize] += 1; // outside consumed rows, inside this family's MTP key
        let q = s.lookup_user(
            &edited,
            edited.len() as u32,
            13000,
            16,
            13000,
            &[],
            &[],
            &[],
        );
        assert!(q.entry.is_none() || s.entry(q.entry.unwrap()).at < at);
        if let Some(id) = q.entry {
            s.release(id);
        }
        let different = s.lookup_user(
            &prompt,
            prompt.len() as u32,
            13000,
            16,
            13000,
            &[],
            &[],
            &[[100, 200]],
        );
        assert!(
            different.entry.is_none() || s.entry(different.entry.unwrap()).at < at
        );
        if let Some(id) = different.entry {
            s.release(id);
        }
    }

    /// Upstream: `prompt_cache_interior_test.zig:233  test "interior state
    /// requires a known long user span, not a long tool or reply tail"`.
    #[test]
    fn interior_state_requires_a_known_long_user_span_not_a_long_tool_or_reply_tail() {
        let prompt = vec![7u32; 13008];
        let f = Fake::default();
        let mut s = Store::new(
            f,
            Rules { chunk: 2048, min_prompt: 0, ..Rules::default() },
            1 << 20,
        );
        for end in [0u32, 1000, 13001] {
            let p = s.begin_user(
                &prompt,
                13000,
                16,
                end,
                &[],
                &[],
                std::ptr::null_mut(),
                &[],
            );
            assert_eq!(p.marks, vec![16, 13000]);
        }
        // Old direct callers and background warm passes supply no user end and
        // retain their previous policy.
        let legacy = s.begin_rewind(
            &prompt,
            13000,
            16,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(legacy.marks, vec![16, 13000]);
    }
}
