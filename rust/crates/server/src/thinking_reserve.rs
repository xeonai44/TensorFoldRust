//! `--thinking-reserve`: with thinking on, the engine gets max_tokens plus the
//! reserve and the answer keeps max_tokens.
//!
//! Port of `zig/src/server/thinking_reserve.zig` (10 lines). Upstream's
//! route-level `thinking_reserve_test.zig` walks are adapted to the pure
//! `apply` contract here; the route harness remains in `chat.rs`.

use tensorfold_engine::Request;

/// Extends the total reply limit while keeping the original answer quota.
///
/// Upstream: `thinking_reserve.zig:5  pub fn apply`.
pub fn apply(request: &mut Request<'_>, reserve: i64, room: i64, think_end: Option<u32>) {
    if reserve <= 0 || think_end.is_none() {
        return;
    }
    request.answer_max = request.max_tokens;
    let sum = i64::from(request.max_tokens).saturating_add(reserve);
    let capped = sum.min(room).min(i64::from(u32::MAX));
    request.max_tokens = u32::try_from(capped.max(0)).unwrap_or(0);
    request.think_end = think_end;
}

#[cfg(test)]
mod tests {
    use super::*;

    const THINK_END: u32 = 300;

    fn request(max_tokens: u32) -> Request<'static> {
        Request {
            max_tokens,
            ..Request::default()
        }
    }

    /// Upstream: `thinking_reserve_test.zig:139  test "the thinking reserve adds to the engine's limit and keeps max_tokens for the answer"`.
    #[test]
    fn the_thinking_reserve_adds_to_the_engines_limit_and_keeps_max_tokens_for_the_answer() {
        let mut r = request(5);
        apply(&mut r, 100, i64::from(4096 - 6), Some(THINK_END));
        assert_eq!(r.max_tokens, 105);
        assert_eq!(r.answer_max, 5);
        assert_eq!(r.think_end, Some(THINK_END));
    }

    /// Upstream: `thinking_reserve_test.zig:147  test "the thinking reserve stops at the context window"`.
    #[test]
    fn the_thinking_reserve_stops_at_the_context_window() {
        let mut r = request(5);
        apply(&mut r, 100, 64 - "prompt".len() as i64, Some(THINK_END));
        assert_eq!(r.max_tokens, 64 - "prompt".len() as u32);
        assert_eq!(r.answer_max, 5);
    }

    /// Upstream: `thinking_reserve_test.zig:155  test "without thinking, an answer limit, or a reserve, max_tokens limits the whole reply"`.
    #[test]
    fn without_thinking_an_answer_limit_or_a_reserve_max_tokens_limits_the_whole_reply() {
        for (reserve, think_end) in [(100i64, None), (0, Some(THINK_END))] {
            let mut r = request(5);
            apply(&mut r, reserve, 4096, think_end);
            assert_eq!(r.max_tokens, 5);
            assert_eq!(r.answer_max, 0);
        }
    }

    /// Upstream: `thinking_reserve_test.zig:164  test "the thinking reserve saturates huge positive values before window and u32 caps"`.
    #[test]
    fn the_thinking_reserve_saturates_huge_positive_values_before_window_and_u32_caps() {
        for (room, expected) in [
            (64i64 - "prompt".len() as i64, 64 - "prompt".len() as u32),
            (i64::MAX, u32::MAX),
        ] {
            let mut r = request(5);
            apply(&mut r, i64::MAX, room, Some(THINK_END));
            assert_eq!(r.max_tokens, expected);
            assert_eq!(r.answer_max, 5);
        }
    }
}
