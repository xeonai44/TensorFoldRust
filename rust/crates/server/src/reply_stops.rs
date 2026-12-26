//! Request stop strings: the visible text ends before the first, and a
//! possible start is held while streaming.
//!
//! Port of `zig/src/server/reply_stops.zig` (142 lines). The synced types
//! already live beside the reply splitter in [`crate::reply_text`], where
//! upstream's `reply_text.zig` and `reply_stops.zig` keep the same `Stops`
//! and `Scan`; this module names the upstream entry point without
//! duplicating the implementation. Its tests are mirrored as
//! `a_resuming_scan_finds_and_holds_the_same_visible_prefix` and
//! `a_resuming_scan_tracks_and_re_searches_its_held_back_suffix` in
//! `reply_text.rs` (whose `splits_and_holds` covers the non-resuming
//! splitter), and upstream's split-scan test here as
//! `split_scan_resuming_searches_return_the_streamed_split_a_fresh_search_does`
//! (driving `logprob_parts::split_thinking_at`, the port's
//! `splitThinkingAt`, `reply_text.zig:121`, with `SplitScan`).

pub use crate::reply_text::{Scan, Stops};

#[cfg(test)]
mod tests {
    use crate::logprob_parts::{split_thinking_at, Close, SplitScan};
    use crate::reply_text::THINK_MARKERS;

    /// Upstream: `reply_stops.zig:101  test "split scan: resuming searches return the streamed split a fresh search does"`.
    #[test]
    fn split_scan_resuming_searches_return_the_streamed_split_a_fresh_search_does() {
        let reply = "\u{3c}think\u{3e}\nfirst half of a plan and the rest of it\n\u{3c}/think\u{3e}\n\nNow the answer, which goes on.";
        let mut scan = SplitScan::default();
        for n in 0..=reply.len() {
            let text = &reply[..n];
            let want = split_thinking_at(text, false, THINK_MARKERS, Close::Spelled, None);
            let got =
                split_thinking_at(text, false, THINK_MARKERS, Close::Spelled, Some(&mut scan));
            assert_eq!(want.reasoning, got.reasoning, "reasoning at {n}");
            assert_eq!(want.answer, got.answer, "answer at {n}");
        }
    }
}
