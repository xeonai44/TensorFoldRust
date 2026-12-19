//! The loop guard on a stream: its cap, a short cycle's latch, and a long
//! repeated passage's close at one token.
//!
//! Port of `zig/src/core/lanes/long_loop_test.zig` (63 lines).

use tensorfold_core::contract::zig_random::Random;
use tensorfold_lanes::long_loop;
use tensorfold_lanes::stream::{self, LOOP_WARM_IN, Reason, Spec, Stream};

/// The emitted length where the guard fired on a repeated 300-token passage,
/// `step` tokens a round (long_loop_test.zig:7).
fn closes_at(step: usize) -> usize {
    let mut r = Random::new(3);
    let mut tokens: Vec<u32> = (0..200)
        .map(|_| 1000 + r.uint_less_than_u32(50000))
        .collect();
    let passage: Vec<u32> = (0..300)
        .map(|_| 1000 + r.uint_less_than_u32(50000))
        .collect();
    while tokens.len() < 4000 {
        let at = tokens.len();
        tokens.push(passage[(at - 200) % passage.len()]);
    }
    let mut s = Stream::init(Spec {
        think_close: &[90, 91, 92],
        think_end: 91,
        loop_guard: true,
        ..Spec::new("long", &[1], 8000)
    });
    let mut at: usize = 0;
    while at < tokens.len() && s.loop_period.is_none() {
        let window = &tokens[at..tokens.len().min(at + step)];
        let take = match stream::loop_cut(&s, window) {
            Some(cut) => &window[..cut + 1],
            None => window,
        };
        s.commit(take, &[]).unwrap();
        at += take.len();
    }
    assert_eq!(s.loop_period, Some(passage.len() as u32));
    assert!(!s.think_open);
    assert_eq!(s.force, vec![90, 91, 92]);
    s.emitted().len()
}

/// Upstream: `long_loop_test.zig:31  test "the loop guard closes a long
/// repeated passage's reasoning at one token, a token at a time or in
/// windows"`.
#[test]
fn the_loop_guard_closes_a_long_repeated_passages_reasoning_at_one_token() {
    // a 300-token passage repeats from token 200: 1,024 repeated tokens
    // after its first copy
    let want = 200 + 300 + long_loop::MIN_REPEAT;
    assert_eq!(closes_at(1), want);
    assert_eq!(closes_at(6), want);
}

/// Upstream: `long_loop_test.zig:38  test "loop guard stops at the cap even
/// when no cycle fires"`.
#[test]
fn the_loop_guard_stops_at_the_cap_even_when_no_cycle_fires() {
    let tokens: [u32; 20] = std::array::from_fn(|i| 100 + i as u32);
    let mut guarded = Stream::init(Spec {
        think_close: &[90, 91, 92],
        think_end: 91,
        loop_guard: true,
        ..Spec::new("guarded", &[1], 10)
    });
    assert_eq!(guarded.commit(&tokens, &[]).unwrap(), 10);
    assert!(guarded.finished && guarded.reason == Reason::Length);
}

/// Upstream: `long_loop_test.zig:47  test "loop guard fires, closes thinking,
/// and latches once"`.
#[test]
fn the_loop_guard_fires_closes_thinking_and_latches_once() {
    let mut tokens: Vec<u32> = (0..LOOP_WARM_IN).map(|i| 1000 + i as u32).collect();
    tokens.extend(std::iter::repeat_n(7, 257));
    let mut s = Stream::init(Spec {
        think_close: &[90, 91, 92],
        think_end: 91,
        loop_guard: true,
        ..Spec::new("loop", &[1], 400)
    });
    assert_eq!(s.commit(&tokens, &[]).unwrap(), 321);
    assert_eq!(s.loop_period, Some(1));
    assert!(!s.finished && !s.think_open && s.force.len() == 3);
    while let Some(token) = s.pop_force() {
        s.commit(&[token], &[]).unwrap();
    }
    assert!(!s.finished && s.force.is_empty());
    s.commit(&[8], &[]).unwrap();
    assert!(!s.finished && s.loop_period == Some(1));
}
