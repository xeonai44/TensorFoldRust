//! The lane host's prompt-cache resume reason on the finished-event contract:
//! a backend's `Begun.why` (`lane_host.zig:326`) or the host cache's lookup
//! `Why` becomes the engine's [`tensorfold_engine::PromptCacheWhy`].
//!
//! Port of the `prompt_cache` field of the finished stats in
//! `zig/src/core/lane_host.zig:326` and the reason-name mapping of
//! `zig/src/core/why.zig:5`.

use tensorfold_engine::{PromptCacheReason, PromptCacheWhy};

/// Map the core reason (upstream `why.zig:5  Reason`) to the engine event's
/// dependency-free copy. Both carry the same fixed set of 19 names.
#[must_use]
pub fn reason_name(reason: crate::why::Reason) -> PromptCacheReason {
    use crate::why::Reason as R;
    match reason {
        R::None => PromptCacheReason::None,
        R::Cold => PromptCacheReason::Cold,
        R::TooShort => PromptCacheReason::TooShort,
        R::Bypass => PromptCacheReason::Bypass,
        R::PromptChanged => PromptCacheReason::PromptChanged,
        R::ReplyChanged => PromptCacheReason::ReplyChanged,
        R::ImageChanged => PromptCacheReason::ImageChanged,
        R::FrameChanged => PromptCacheReason::FrameChanged,
        R::RowsChanged => PromptCacheReason::RowsChanged,
        R::EndsInside => PromptCacheReason::EndsInside,
        R::OffGrid => PromptCacheReason::OffGrid,
        R::BetweenMarks => PromptCacheReason::BetweenMarks,
        R::Evicted => PromptCacheReason::Evicted,
        R::Shed => PromptCacheReason::Shed,
        R::Expired => PromptCacheReason::Expired,
        R::Cleared => PromptCacheReason::Cleared,
        R::NotKept => PromptCacheReason::NotKept,
        R::RestoreFailed => PromptCacheReason::RestoreFailed,
    }
}

/// A finished reply's `stats.prompt_cache`: the host cache's lookup reason
/// when the host keeps states, else the backend's begun why; `cached` is the
/// stream's restored token count (`ended` turns a short restore into
/// `restore_failed`). Upstream: `lane_host.zig:326`.
#[must_use]
pub fn finished(
    has_cache: bool,
    job_why: crate::why::Why,
    stream_why: Option<crate::why::Why>,
    cached: u32,
) -> Option<PromptCacheWhy> {
    let why = if has_cache { job_why } else { stream_why? }.ended(cached);
    Some(PromptCacheWhy {
        reason: reason_name(why.reason),
        shared: why.shared,
        resumed: why.resumed,
    })
}
