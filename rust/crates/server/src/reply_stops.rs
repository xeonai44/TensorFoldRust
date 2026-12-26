//! Request stop strings: the visible text ends before the first, and a
//! possible start is held while streaming.
//!
//! Port of `zig/src/server/reply_stops.zig` (142 lines). The synced types
//! already live beside the reply splitter in [`crate::reply_text`], where
//! upstream's `reply_text.zig` and `reply_stops.zig` keep the same `Stops`
//! and `Scan`; this module names the upstream entry point without
//! duplicating the implementation. Its three tests are mirrored as
//! `a_resuming_scan_finds_and_holds_the_same_visible_prefix`,
//! `a_resuming_scan_tracks_and_re_searches_its_held_back_suffix` and
//! (the split-scan test's host-runnable form) `splits_and_holds` in
//! `reply_text.rs`'s tests.
//!
//! Gap: upstream's second test drives `reply_text.SplitScan` (`splitThinkingAt`'s
//! resuming form, `reply_text.zig:121`); the port's `split_thinking` does not
//! carry that resuming scan yet, so only the splitter's non-resuming form is
//! covered there.

pub use crate::reply_text::{Scan, Stops};
