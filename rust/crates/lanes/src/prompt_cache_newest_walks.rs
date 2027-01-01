//! Returning conversations retain their newest state before redundant copies,
//! including equal-born reply ends.
//!
//! Port of the remaining walks of `zig/src/core/lanes/prompt_cache_newest_test.zig`
//! (102 lines; 5 walks). The two other walks of that file are already mirrored
//! as `prompt_cache_policy::tests::{equal_born_reply_links_evict_its_redundant_endpoint_before_an_older_conversation,
//! a_re_rendered_reply_does_not_pin_its_equal_born_endpoint_as_a_branch}`;
//! this module adds the three that had no Rust counterpart:
//! `:17` cyclic conversations, `:60` a reply replacing its own equal-born
//! endpoint, and `:73` an identical resend not pinning an endpoint.
//!
//! Labelled adaptations: the fake's `pass` and `keepBorn` helpers become
//! `Fake::pass` + `Store::keep_born`; upstream's raw `*Fake.State` cast is the
//! owned `Saved` downcast (`State::at_sum`); `Store::find` returns an entry id
//! and `Store::entry(id)` reads the same `at`/`branched`.

use crate::prompt_cache::{Plan, Rules, Store};
use crate::prompt_cache_fake::{Fake, State, fresh};
use tensorfold_core::prompt_rules::Warm;

fn put(f: &Fake, s: &mut Store<Fake>, words: &[u32], born: u32, at: u32) {
    let plan = Plan::default();
    let mut f = f.clone();
    f.pass(s, &words[..at as usize], &plan);
    assert!(s.keep_born(words, born, at, std::ptr::null_mut(), &[], &[]));
}

/// Upstream: "newest cache: eight cyclic conversations keep every reply end
/// above the old three-copy fit" (`prompt_cache_newest_test.zig:17`).
#[test]
fn eight_cyclic_conversations_keep_every_reply_end_above_the_old_three_copy_fit() {
    let n = 8usize;
    let f = Fake::default();
    let mut s = Store::new(
        f.clone(),
        Rules {
            warm: Warm::On,
            min_prompt: 0,
            ..Rules::default()
        },
        (n * 176) as u64,
    );
    let mut words = [[0u32; 80]; 8];
    for (i, conversation) in words.iter_mut().enumerate() {
        let id = i + 1;
        for (j, word) in conversation.iter_mut().enumerate() {
            *word = (id * 1000 + j) as u32;
        }
    }
    for turn in 0..6u32 {
        for conversation in &words {
            let len = 24 + turn * 8;
            if turn > 0 {
                let id = s
                    .find(&conversation[..len as usize], &[], &[])
                    .expect("NewestReplyEvicted");
                let e = s.entry(id);
                assert_eq!(len - 4, e.at);
                let (state_at, state_sum) = e
                    .saved
                    .downcast_ref::<State>()
                    .expect("the fake's state")
                    .at_sum();
                assert_eq!(e.at, state_at);
                assert_eq!(fresh(&conversation[..e.at as usize]), state_sum);
                s.resumed(id, &conversation[..len as usize], true);
            }
            put(&f, &mut s, &conversation[..len as usize], len, len - 8);
            put(&f, &mut s, &conversation[..len as usize], len, len);
            put(
                &f,
                &mut s,
                &conversation[..(len + 4) as usize],
                len,
                len + 4,
            );
            assert!(s.held() <= s.budget());
            assert_eq!(s.entries.len(), f.0.borrow().live);
        }
    }
    assert!(s.counts.evicted > n as u64);
}

/// Upstream: "newest cache: a reply replaces its own equal-born endpoint when
/// only two newest states fit" (`prompt_cache_newest_test.zig:60`).
#[test]
fn a_reply_replaces_its_own_equal_born_endpoint_when_only_two_newest_states_fit() {
    let f = Fake::default();
    let mut s = Store::new(
        f.clone(),
        Rules {
            warm: Warm::On,
            min_prompt: 0,
            ..Rules::default()
        },
        220,
    );
    let other = [90u32, 91, 92, 93, 94, 95, 96, 97];
    let own = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    put(&f, &mut s, &other, 8, 7);
    put(&f, &mut s, &own[..8], 8, 7);
    put(&f, &mut s, &own[..12], 8, 12);
    assert!(s.find(&other, &[], &[]).is_some());
    let id = s.find(&own, &[], &[]).expect("the own state");
    assert_eq!(12, s.entry(id).at);
}

/// Upstream: "newest cache: an identical resend does not pin an endpoint ahead
/// of another conversation's newest" (`prompt_cache_newest_test.zig:73`).
#[test]
fn an_identical_resend_does_not_pin_an_endpoint_ahead_of_another_conversations_newest() {
    let f = Fake::default();
    let mut s = Store::new(
        f.clone(),
        Rules {
            warm: Warm::On,
            min_prompt: 0,
            ..Rules::default()
        },
        330,
    );
    let other = [90u32, 91, 92, 93, 94, 95, 96, 97];
    let own = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let new = [50u32, 51, 52, 53, 54, 55, 56, 57];
    put(&f, &mut s, &other, 8, 7);
    put(&f, &mut s, &own[..8], 8, 7);
    put(&f, &mut s, &own[..12], 8, 12);
    let endpoint = s.find(&own[..8], &[], &[]).expect("the endpoint");
    s.resumed(endpoint, &own[..8], true);
    assert!(!s.entry(endpoint).branched);
    put(&f, &mut s, &new, 8, 8);
    assert!(s.find(&other, &[], &[]).is_some());
    let id = s.find(&own, &[], &[]).expect("the own state");
    assert_eq!(12, s.entry(id).at);
}
