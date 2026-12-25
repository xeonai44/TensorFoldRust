//! The events a submitted request raises, and a finished reply's stats.
//!
//! Port of the `Reason`, `Stats`, `PromptCacheWhy` and `Event` declarations of
//! `zig/src/core/engine_api.zig` and `zig/src/core/engine_stats.zig`.

use crate::grammar_time::Sum as GrammarTimeSum;
use crate::logprob::LogprobRow;

/// Upstream: `engine_api.zig:81  pub const Reason = enum { stop, length, cancelled, failed, silence };`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reason {
    #[default]
    Stop,
    Length,
    Cancelled,
    Failed,
    /// A speech reply ended in a long silence (`SpeechRequest`'s silence guard).
    Silence,
}

/// Why a prompt resumed no further (#3686): the engine-side spelling of
/// `lanes::why::Why`, carried in [`Stats::prompt_cache`].
///
/// Upstream: `prompt_cache_why.zig:5  pub const Reason = lanes.why.Reason`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PromptCacheReason {
    /// resumed as deep as any kept or remembered prompt shares, within SLACK tokens
    None,
    /// nothing kept shares the prompt
    Cold,
    /// the prompt is below the family's shortest kept prompt
    TooShort,
    /// no lookup: a prompt-only, prompt-logprobs or untaught request, past the window, or a failed lookup
    #[default]
    Bypass,
    /// the prompt parts from a kept prompt at `shared`, outside a reply the engine wrote
    PromptChanged,
    /// it parts inside a reply the engine wrote: the template re-rendered the model's own output
    ReplyChanged,
    /// an image at `shared` differs (another picture, or the same one re-sized)
    ImageChanged,
    /// a kept state matches the tokens, but the family's image frame differs
    FrameChanged,
    /// a kept state matches the tokens, but its decoded rows' arithmetic differs
    RowsChanged,
    /// a kept state matches, but the prompt ends inside it: a state must leave a row to compute
    EndsInside,
    /// a kept state matches, but not at one of this request's chunk starts
    OffGrid,
    /// the prompt extends a kept prompt, but no state was kept between the resume point and `shared`
    BetweenMarks,
    /// the deeper state was removed for room
    Evicted,
    /// the deeper state was removed under memory pressure
    Shed,
    /// the deeper state expired (the backend dropped it, or a peer could not resume it)
    Expired,
    /// the deeper state went when the weights changed
    Cleared,
    /// the deeper state was never kept: memory pressure, the budget, promised room, or a failed save
    NotKept,
    /// the deeper state was found, but its restore was refused
    RestoreFailed,
}

/// A request's resume reason, `shared` the longest prefix it shares with a
/// kept or remembered prompt.
///
/// Upstream: `lanes/why.zig:30  pub const Why` (re-exported by
/// `prompt_cache_why.zig`). `tensorfold_core::why::Why` is the internal copy;
/// this engine-contract copy keeps the crate dependency-free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptCacheWhy {
    pub reason: PromptCacheReason,
    pub shared: u32,
    /// planned at lookup; `ended` makes it what the backend restored
    /// (`cached_tokens`).
    pub resumed: u32,
}

impl PromptCacheWhy {
    /// The tokens resumed less than planned: the backend refused the restore.
    ///
    /// Upstream: `lanes/why.zig:37  pub fn ended`.
    pub fn ended(mut self, resumed: u32) -> PromptCacheWhy {
        if resumed < self.resumed {
            self.reason = PromptCacheReason::RestoreFailed;
        }
        self.shared = self.shared.max(resumed);
        self.resumed = resumed;
        self
    }

    /// The shared tokens not resumed.
    pub fn lost(self) -> u32 {
        self.shared.saturating_sub(self.resumed)
    }
}

/// What a finished reply's rounds did, for its runtime fields and /metrics.
///
/// Upstream: `engine_stats.zig:3  pub const Stats`. The Zig defaults are
/// empty slices and zeros; Rust uses empty `Vec`s, which the engines fill per
/// reply.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub rounds: u64,
    /// Window and fill timings of the reply's grammar work, when measured.
    pub grammar: Option<GrammarTimeSum>,
    pub drafted: u64,
    pub accepted: u64,
    /// The narrowest verify window of the reply's rounds (drafted replies: 2 or more).
    pub min_rows: u32,
    pub prefill_widths: Vec<u32>,
    pub prefill_raised: Vec<bool>,
    /// The loop period that ended or interrupted the think block, if any.
    pub loop_period: Option<u32>,
    /// Prompt prefill duration measured by the engine host, in seconds.
    pub prefill_seconds: Option<f64>,
    /// The GPU-busy seconds of the forward passes the reply ran in, where
    /// profiling times them (TF_Q27_PROFILE).
    pub gpu_seconds: Option<f64>,
    /// The folded-memory version the request routed against, fixed when it was
    /// opened (None: no memory served).
    pub memory_version: Option<u64>,
    /// Seconds from engine submission to first admission; an engine that
    /// admits immediately leaves zero.
    pub queued_seconds: f64,
    /// Why the prompt resumed no further (#3686); None: the engine's store does
    /// not say.
    pub prompt_cache: Option<PromptCacheWhy>,
    /// The drafter's own counters as a JSON object, or empty.
    pub telemetry_json: String,
}

/// A failed reply's machine-readable cause, independent of its human-facing
/// message.
///
/// Upstream: `engine_api.zig:96  pub const FailureCode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureCode {
    HandoverNotLoaded,
}

impl FailureCode {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            FailureCode::HandoverNotLoaded => "handover_not_loaded",
        }
    }

    /// Parse the public tag name, else None.
    pub fn parse(name: &str) -> Option<FailureCode> {
        match name {
            "handover_not_loaded" => Some(FailureCode::HandoverNotLoaded),
            _ => None,
        }
    }
}

/// `done` of a prompt's `total` rows are in the cache, `cached` of them restored
/// from a kept prefix.
///
/// Upstream: `engine_api.zig:93  pub const Progress`. The [`Event::Progress`]
/// variant carries these fields inline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub done: u32,
    pub total: u32,
    pub cached: u32,
}

/// Why a reply ended, with its stats and the failure message when it failed.
///
/// Upstream folds this into `Event.finished`; Rust splits the terminal record out so the
/// borrow on `Event::Tokens`/`Event::Logprobs` rows stays simple. The upstream `message`
/// is a slice valid only during the call; here it is owned (a terminal record, delivered
/// once, so ownership is the cheaper contract).
#[derive(Clone, Debug, Default)]
pub struct Finished {
    pub reason: Reason,
    pub stats: Stats,
    pub message: String,
    /// A failed reply's machine-readable cause, independent of `message`.
    pub failure_code: Option<FailureCode>,
}

/// One event for a submitted request, in order.
///
/// Upstream: `engine_api.zig:100  pub const Event = union(enum) { prefilled,
/// progress, logprobs, prompt_logprobs, tokens, audio, finished }`. The Zig
/// rows are slices "valid only during the call"; the Rust borrows carry
/// exactly that lifetime.
// A finished event owns its message and full stats; keeping `Finished` inline
// preserves the public event shape callers match on (boxing would change it).
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Event<'a> {
    /// The prompt is in the cache: that many of its tokens came from a kept prefix.
    Prefilled(u32),
    /// The next `Tokens` event's logprob rows, one a token (`logprobs` requests); valid
    /// only during the call.
    Logprobs(&'a [LogprobRow]),
    /// The prompt's rows, one a prompt token after the first, right after
    /// `Prefilled` (`prompt_logprobs` requests).
    PromptLogprobs(&'a [LogprobRow]),
    /// Tokens committed for this request, in order; valid only during the call.
    Tokens(&'a [u32]),
    /// Mono PCM samples published so far by a streamed speech request; the
    /// request's `pcm[..n]` is final for the caller to read.
    Audio(usize),
    /// Prompt progress of a `return_progress` request: rows done of the total,
    /// and how many came from the cache.
    Progress { done: u32, total: u32, cached: u32 },
    /// The reply ended; nothing follows.
    Finished(Finished),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar_time::Sum;

    #[test]
    fn stats_carry_grammar_gpu_memory_queue_and_prompt_cache_fields() {
        let s = Stats {
            rounds: 3,
            grammar: Some(Sum {
                windows: 2,
                fills: 1,
                window_ns: 10,
                fill_ns: 4,
            }),
            drafted: 8,
            accepted: 6,
            min_rows: 2,
            prefill_widths: vec![128, 64],
            prefill_raised: vec![true, false],
            loop_period: Some(5),
            prefill_seconds: Some(0.5),
            gpu_seconds: Some(0.25),
            memory_version: Some(41),
            queued_seconds: 0.125,
            prompt_cache: Some(PromptCacheWhy {
                reason: PromptCacheReason::ImageChanged,
                shared: 32,
                resumed: 16,
            }),
            telemetry_json: "{\"kind\":\"ngram\"}".into(),
        };
        assert_eq!(s.grammar.unwrap().windows, 2);
        assert_eq!(s.gpu_seconds, Some(0.25));
        assert_eq!(s.memory_version, Some(41));
        assert_eq!(s.queued_seconds, 0.125);
        assert_eq!(
            s.prompt_cache.unwrap().reason,
            PromptCacheReason::ImageChanged
        );
        let d = Stats::default();
        assert_eq!(
            (d.rounds, d.drafted, d.accepted, d.min_rows),
            (0, 0, 0, 0)
        );
        assert!(d.grammar.is_none()
            && d.loop_period.is_none()
            && d.prefill_seconds.is_none()
            && d.gpu_seconds.is_none()
            && d.memory_version.is_none()
            && d.prompt_cache.is_none());
        assert_eq!(d.queued_seconds, 0.0);
        assert!(d.prefill_widths.is_empty() && d.prefill_raised.is_empty());
        assert!(d.telemetry_json.is_empty());
    }

    #[test]
    fn prompt_cache_why_ended_and_lost_follow_upstream() {
        let w = PromptCacheWhy {
            reason: PromptCacheReason::None,
            shared: 40,
            resumed: 40,
        };
        assert_eq!(w.lost(), 0);
        let e = w.ended(4);
        assert_eq!(e.reason, PromptCacheReason::RestoreFailed);
        assert_eq!((e.shared, e.resumed, e.lost()), (40, 4, 36));
        assert_eq!(w.ended(40).reason, PromptCacheReason::None);
        assert_eq!(PromptCacheWhy::default().reason, PromptCacheReason::Bypass);
    }

    #[test]
    fn reason_silence_is_distinct_and_audio_events_are_available() {
        assert_ne!(Reason::Silence, Reason::Stop);
        let ev = Event::Audio(128);
        assert!(matches!(ev, Event::Audio(128)));
    }

    /// Port-added: the failure code round-trips through its public tag name
    /// and the finished record defaults it to None.
    #[test]
    fn failure_code_names_and_default_finished() {
        let code = FailureCode::HandoverNotLoaded;
        assert_eq!(code.name(), "handover_not_loaded");
        assert_eq!(FailureCode::parse(code.name()), Some(code));
        assert_eq!(FailureCode::parse("other"), None);
        let done = Finished::default();
        assert_eq!(done.failure_code, None);
        assert_eq!(done.reason, Reason::Stop);
        assert_eq!(done.message, "");
        let p = Progress {
            done: 2,
            total: 4,
            cached: 1,
        };
        assert_eq!((p.done, p.total, p.cached), (2, 4, 1));
    }
}
