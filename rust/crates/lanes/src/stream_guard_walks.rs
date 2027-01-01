//! Stream guard walks: the answer limit after thinking and the long repeated
//! passage close.
//!
//! Mirrors the remaining unmirrored walks of
//! `zig/src/core/lanes/stream_test.zig` (43 lines, 3 walks; the first two are
//! mirrored inline in `stream.rs`) and
//! `zig/src/core/lanes/long_loop_test.zig` (63 lines, 3 walks; the two loop
//! guard walks are mirrored inline in `stream.rs`, the long-passage close is
//! not). Test-only.

use crate::long_loop;
use crate::stream::{self, Reason, Spec, Stream};
use tensorfold_core::test_rng::Rng;

/// Mirrors `stream_test.zig:29` test "answer_max limits the reply after the
/// think block, not the reasoning".
#[test]
fn answer_max_limits_the_reply_after_the_think_block() {
    let mut s = Stream::init(Spec {
        id: "answer",
        prompt: &[1],
        max_new: 12,
        think_end: 91,
        answer_max: 2,
        ..Spec::new("answer", &[1], 12)
    });
    assert_eq!(s.commit(&[5, 6, 7, 8, 91], &[]).unwrap(), 5);
    assert!(!s.finished);
    assert_eq!(s.budget_left(), 2);
    assert_eq!(s.commit(&[10, 11, 12], &[]).unwrap(), 2);
    assert!(s.finished);
    assert_eq!(s.reason, Reason::Length);
    let mut long = Stream::init(Spec {
        id: "long",
        prompt: &[1],
        max_new: 4,
        think_end: 91,
        answer_max: 2,
        ..Spec::new("long", &[1], 4)
    });
    assert_eq!(long.commit(&[5, 6, 7, 8, 9], &[]).unwrap(), 4);
    assert_eq!(long.reason, Reason::Length);
}

/// Upstream `long_loop_test.zig:7 closesAt`: the emitted length where the guard
/// fired on a repeated 300-token passage, `step` tokens a round. Labelled
/// adaptation: the pseudorandom stream uses the port's deterministic
/// `test_rng::Rng` (SplitMix64) instead of Zig's `std.Random.DefaultPrng`; the
/// asserted length depends only on the repeated passage, not the drawn words.
fn closes_at(step: usize) -> usize {
    let mut rng = Rng::new(3);
    let mut tokens: Vec<u32> = Vec::new();
    for _ in 0..200 {
        tokens.push(1000 + rng.less_than(50000));
    }
    let mut passage = [0u32; 300];
    for t in &mut passage {
        *t = 1000 + rng.less_than(50000);
    }
    while tokens.len() < 4000 {
        let at = (tokens.len() - 200) % passage.len();
        tokens.push(passage[at]);
    }
    let mut s = Stream::init(Spec {
        id: "long",
        prompt: &[1],
        max_new: 8000,
        think_close: &[90, 91, 92],
        think_end: 91,
        loop_guard: true,
        ..Spec::new("long", &[1], 8000)
    });
    let mut at: usize = 0;
    while at < tokens.len() && s.loop_period.is_none() {
        let window = &tokens[at..(at + step).min(tokens.len())];
        let take = match stream::loop_cut(&s, window) {
            Some(cut) => &window[..cut + 1],
            None => window,
        };
        s.commit(take, &[]).unwrap();
        at += take.len();
    }
    assert_eq!(s.loop_period, Some(passage.len() as u32));
    assert!(!s.think_open && s.force == [90, 91, 92]);
    s.emitted().len()
}

/// Mirrors `long_loop_test.zig:31` test "the loop guard closes a long repeated
/// passage's reasoning at one token, a token at a time or in windows".
#[test]
fn the_loop_guard_closes_a_long_repeated_passage_at_one_token() {
    let want = 200 + 300 + long_loop::MIN_REPEAT;
    assert_eq!(closes_at(1), want);
    assert_eq!(closes_at(6), want);
}
