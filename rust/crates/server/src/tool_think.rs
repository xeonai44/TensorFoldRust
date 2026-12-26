//! A required or named call closes the think block early enough to leave room
//! for the call.
//!
//! Port of `zig/src/server/tool_think.zig` (12 lines).

use tensorfold_engine::Request;

/// Closes the think block early for a required or named tool call, keeping
/// `max_tokens / 4` (at least 256) tokens for the call.
///
/// Upstream: `apply` (tool_think.zig:5).
pub fn apply<'a>(
    request: &mut Request<'a>,
    required: bool,
    think_close: &'a [u32],
    think_end: Option<u32>,
) {
    if !required || think_close.is_empty() {
        return;
    }
    let room = 256u32.max(request.max_tokens / 4);
    let cap = request.max_tokens.saturating_sub(room);
    let budget = if request.think_budget > 0 {
        request.think_budget.min(cap)
    } else {
        cap
    };
    request.think_budget = 1.max(budget);
    request.think_close = think_close;
    request.think_end = think_end;
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLOSE: [u32; 2] = [97, 98];

    fn request(max_tokens: u32, think_budget: u32) -> Request<'static> {
        let mut r = Request {
            max_tokens,
            ..Request::default()
        };
        r.think_budget = think_budget;
        r
    }

    /// Port-added: a required call caps an open budget at max_tokens minus
    /// the room and sets the close markers.
    #[test]
    fn a_required_call_caps_the_budget_and_sets_the_close_markers() {
        let mut r = request(300, 0);
        apply(&mut r, true, &CLOSE, Some(98));
        assert_eq!(r.think_budget, 300 - 256);
        assert_eq!(r.think_close, &CLOSE);
        assert_eq!(r.think_end, Some(98));

        let mut r = request(4096, 3000);
        apply(&mut r, true, &CLOSE, Some(98));
        assert_eq!(r.think_budget, 3000);
        let mut r = request(4096, 4000);
        apply(&mut r, true, &CLOSE, Some(98));
        assert_eq!(r.think_budget, 3072);
        assert_eq!(r.think_close, &CLOSE);
    }

    /// Port-added: optional calls, an empty close marker list, and tiny
    /// max_tokens leave the request as it was or clamp to one token.
    #[test]
    fn optional_or_empty_closers_leave_the_request_alone_and_tiny_limits_clamp_to_one() {
        let mut r = request(4096, 77);
        apply(&mut r, false, &CLOSE, Some(98));
        assert_eq!(r.think_budget, 77);
        assert!(r.think_close.is_empty());
        assert_eq!(r.think_end, None);

        let mut r = request(4096, 77);
        apply(&mut r, true, &[], Some(98));
        assert_eq!(r.think_budget, 77);
        assert!(r.think_close.is_empty());
        assert_eq!(r.think_end, None);

        let mut r = request(100, 0);
        apply(&mut r, true, &CLOSE, Some(98));
        assert_eq!(r.think_budget, 1);
    }
}
