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

/// The stop window Inkling 2's byte tokens use: the longest stop's bytes plus
/// 8 (a character may span several byte tokens).
///
/// Upstream: `chat_inkling2.stopWindow` (chat_inkling2.zig:47), read by
/// `stop_hook.zig:16`.
#[must_use]
pub fn stop_window(strings: &[&str]) -> usize {
    strings.iter().map(|s| s.len()).max().unwrap_or(0) + 8
}

/// Whether the text holds any stop string.
///
/// Upstream: `stop_hook.zig:20`.
#[must_use]
pub fn text_holds(text: &str, stops: &[&str]) -> bool {
    stops.iter().any(|stop| text.contains(stop))
}

/// The host-testable half of `StopHook.check`: the newest tokens' decoded
/// text holds one of the request's stop strings.
///
/// Upstream: `stop_hook.zig:10  StopHook.check`. `inkling` selects
/// [`stop_window`] instead of [`Stops::tail`]; the real Inkling lossy decode
/// (`tokenBytes`) is the caller's `decode` (the port's Inkling byte decode is
/// a gap in `inkling2_reply`). A decode failure reads as no match, as
/// upstream's `catch return false`.
#[must_use]
pub fn hook_check(
    emitted: &[u32],
    stops: &[&str],
    inkling: bool,
    decode: impl FnOnce(&[u32]) -> Option<String>,
) -> bool {
    let window = if inkling {
        stop_window(stops)
    } else {
        Stops { strings: stops }.tail()
    };
    let tail = &emitted[emitted.len().saturating_sub(window)..];
    match decode(tail) {
        Some(text) => text_holds(&text, stops),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    /// Port-added: `stop_hook.zig:10  StopHook.check` — the newest window's
    /// decoded text holds a stop, an older stop outside the window does not,
    /// and a decode failure reads as no match.
    #[test]
    fn the_stop_hook_checks_only_the_newest_window_and_a_decode_failure_misses() {
        let byte_decode = |ids: &[u32]| Some(ids.iter().map(|&id| id as u8 as char).collect::<String>());
        let stops = ["world"];
        let emitted: Vec<u32> = "hello world".bytes().map(u32::from).collect();
        assert!(hook_check(&emitted, &stops, false, byte_decode));
        // a stop old enough to fall out of the tail window is not seen
        let long: Vec<u32> = "world then a great deal more text after it".bytes().map(u32::from).collect();
        assert!(!hook_check(&long, &stops, false, byte_decode));
        // Inkling's window counts the stop's bytes plus 8 and observes the same
        // newest tokens; a decode failure never matches
        assert_eq!(stop_window(&stops), 13);
        assert!(hook_check(&emitted, &stops, true, byte_decode));
        assert!(!hook_check(&emitted, &stops, false, |_| None));
        assert!(!hook_check(&emitted, &[], false, byte_decode));
    }
}
