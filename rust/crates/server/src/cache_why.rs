//! A reply's prompt-cache reason (#3686): the TF_CACHE_WHY object, the done
//! line's fields and the /metrics series.
//!
//! Port of `zig/src/server/cache_why.zig` (115 lines). Relevant upstream tests
//! from `cache_why_test.zig` that do not need a full chat route are mirrored
//! here; the route-level walks remain documented gaps.

use serde_json::{json, Map, Value};
use tensorfold_engine::event::{PromptCacheReason, PromptCacheWhy};

/// The number of prompt-cache reasons (`api.prompt_cache.why.reasons`).
///
/// Upstream: `prompt_cache_why.zig`'s reason enum length.
pub const REASONS: usize = 18;

/// The reason's fixed snake_case name, as Zig's `@tagName` prints it.
///
/// Upstream: `cache_why.zig:16  @tagName(w.reason)`.
#[must_use]
pub fn reason_name(reason: PromptCacheReason) -> &'static str {
    match reason {
        PromptCacheReason::None => "none",
        PromptCacheReason::Cold => "cold",
        PromptCacheReason::TooShort => "too_short",
        PromptCacheReason::Bypass => "bypass",
        PromptCacheReason::PromptChanged => "prompt_changed",
        PromptCacheReason::ReplyChanged => "reply_changed",
        PromptCacheReason::ImageChanged => "image_changed",
        PromptCacheReason::FrameChanged => "frame_changed",
        PromptCacheReason::RowsChanged => "rows_changed",
        PromptCacheReason::EndsInside => "ends_inside",
        PromptCacheReason::OffGrid => "off_grid",
        PromptCacheReason::BetweenMarks => "between_marks",
        PromptCacheReason::Evicted => "evicted",
        PromptCacheReason::Shed => "shed",
        PromptCacheReason::Expired => "expired",
        PromptCacheReason::Cleared => "cleared",
        PromptCacheReason::NotKept => "not_kept",
        PromptCacheReason::RestoreFailed => "restore_failed",
    }
}

/// Every reason in enum order (`std.enums.values(Reason)`).
pub const REASON_VALUES: [PromptCacheReason; REASONS] = [
    PromptCacheReason::None,
    PromptCacheReason::Cold,
    PromptCacheReason::TooShort,
    PromptCacheReason::Bypass,
    PromptCacheReason::PromptChanged,
    PromptCacheReason::ReplyChanged,
    PromptCacheReason::ImageChanged,
    PromptCacheReason::FrameChanged,
    PromptCacheReason::RowsChanged,
    PromptCacheReason::EndsInside,
    PromptCacheReason::OffGrid,
    PromptCacheReason::BetweenMarks,
    PromptCacheReason::Evicted,
    PromptCacheReason::Shed,
    PromptCacheReason::Expired,
    PromptCacheReason::Cleared,
    PromptCacheReason::NotKept,
    PromptCacheReason::RestoreFailed,
];

fn reason_index(reason: PromptCacheReason) -> usize {
    reason as usize
}

/// The `tensorfold.prompt_cache` object: the reason, N, what resumed and was
/// lost, and the message holding N.
///
/// Upstream: `cache_why.zig:11  pub fn value`.
#[must_use]
pub fn value(w: &PromptCacheWhy, starts: &[u32], is_chat: bool) -> Value {
    let mut o = Map::new();
    o.insert(
        "reason".into(),
        Value::String(reason_name(w.reason).into()),
    );
    o.insert("shared".into(), json!(w.shared));
    o.insert("resumed".into(), json!(w.resumed));
    o.insert("lost".into(), json!(w.lost()));
    if is_chat {
        if let Some(m) = message_at(starts, w.shared) {
            o.insert("message".into(), json!(m));
        }
    }
    Value::Object(o)
}

/// Puts the `tensorfold.prompt_cache` field on a reply's runtime object when
/// the engine reported a reason (TF_CACHE_WHY on).
///
/// Upstream: `chat_generation.zig:471`.
pub fn apply(runtime: &mut Value, why: Option<&PromptCacheWhy>, starts: &[u32], is_chat: bool) {
    if let Some(w) = why {
        runtime["prompt_cache"] = value(w, starts, is_chat);
    }
}

/// The rendered message holding token `n`, using exact starts rather than
/// token spellings.
///
/// Upstream: `cache_why.zig:23  pub fn messageAt`.
#[must_use]
pub fn message_at(starts: &[u32], n: u32) -> Option<u32> {
    if starts.is_empty() {
        return None;
    }
    let mut found: u32 = 0;
    for &start in starts {
        if start > n {
            break;
        }
        if start > 0 {
            found += 1;
        }
    }
    Some(found)
}

/// The done line's ` cache=<reason>`, with ` at=<N> lost=<L>` past `none`:
/// positions only, never token ids.
///
/// Upstream: `cache_why.zig:34  pub fn logged`.
#[must_use]
pub fn logged(why: Option<&PromptCacheWhy>) -> String {
    let Some(w) = why else {
        return String::new();
    };
    if w.reason == PromptCacheReason::None {
        return " cache=none".into();
    }
    format!(
        " cache={} at={} lost={}",
        reason_name(w.reason),
        w.shared,
        w.lost()
    )
}

/// Requests and lost tokens by reason, for /metrics: one counter a reason, so
/// the labels are bounded.
///
/// Upstream: `cache_why.zig:39  pub const Counts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Counts {
    pub lookups: [u64; REASONS],
    pub lost: [u64; REASONS],
}

impl Default for Counts {
    fn default() -> Counts {
        Counts {
            lookups: [0; REASONS],
            lost: [0; REASONS],
        }
    }
}

impl Counts {
    /// Upstream: `cache_why.zig:43  pub fn note`.
    pub fn note(&mut self, w: &PromptCacheWhy) {
        let i = reason_index(w.reason);
        self.lookups[i] += 1;
        self.lost[i] += u64::from(w.lost());
    }

    /// Upstream: `cache_why.zig:48  pub fn render`.
    pub fn render(&self, out: &mut String, prefix: &str) {
        use std::fmt::Write as _;
        let _ = writeln!(
            out,
            "# HELP {prefix}prompt_cache_lookups_total Finished requests by why their prompt resumed no further."
        );
        let _ = writeln!(out, "# TYPE {prefix}prompt_cache_lookups_total counter");
        for r in REASON_VALUES {
            let _ = writeln!(
                out,
                "{prefix}prompt_cache_lookups_total{{reason=\"{}\"}} {}",
                reason_name(r),
                self.lookups[reason_index(r)]
            );
        }
        let _ = writeln!(
            out,
            "# HELP {prefix}prompt_cache_lost_tokens_total Prompt tokens shared with a kept prompt but prefilled again, by reason."
        );
        let _ = writeln!(out, "# TYPE {prefix}prompt_cache_lost_tokens_total counter");
        for r in REASON_VALUES {
            let _ = writeln!(
                out,
                "{prefix}prompt_cache_lost_tokens_total{{reason=\"{}\"}} {}",
                reason_name(r),
                self.lost[reason_index(r)]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cache_why_test.zig:147  test "cache why: the message holding N uses rendered starts, including the last message"`.
    #[test]
    fn cache_why_the_message_holding_n_uses_rendered_starts_including_the_last_message() {
        let starts = [3u32, 6];
        assert_eq!(message_at(&starts, 2), Some(0));
        assert_eq!(message_at(&starts, 4), Some(1));
        assert_eq!(message_at(&starts, 8), Some(2));
        assert_eq!(message_at(&[], 4), None);
    }

    /// Upstream: `cache_why_test.zig:56  test "cache why: off, a reply has no prompt_cache field; on, the field is its only difference"` (the object's shape).
    #[test]
    fn cache_why_the_object_carries_the_reason_positions_and_message() {
        let w = PromptCacheWhy {
            reason: PromptCacheReason::Evicted,
            shared: 40,
            resumed: 0,
        };
        let v = value(&w, &[3, 20, 39], true);
        assert_eq!(v["reason"], "evicted");
        assert_eq!(v["shared"], 40);
        assert_eq!(v["resumed"], 0);
        assert_eq!(v["lost"], 40);
        assert_eq!(v["message"], 3);
        // a raw completion gets no message key
        let raw = value(&w, &[3, 20, 39], false);
        assert!(raw.get("message").is_none());
        // a template whose message openers are unknown gets none either
        let none = value(&w, &[], true);
        assert!(none.get("message").is_none());
    }

    /// Upstream: `cache_why_test.zig:78  test "cache why: the done line names the reason, and N and the loss past none; an engine that says nothing adds nothing"`.
    #[test]
    fn cache_why_the_done_line_names_the_reason_and_n_and_the_loss_past_none() {
        let evicted = PromptCacheWhy {
            reason: PromptCacheReason::Evicted,
            shared: 40,
            resumed: 0,
        };
        assert_eq!(logged(Some(&evicted)), " cache=evicted at=40 lost=40");
        let none = PromptCacheWhy {
            reason: PromptCacheReason::None,
            shared: 1,
            resumed: 1,
        };
        assert_eq!(logged(Some(&none)), " cache=none");
        assert_eq!(logged(None), "");
    }

    /// Upstream: `cache_why_test.zig:95  test "cache why: /metrics has one lookups and one lost-tokens series a reason, and they count each finished request"`.
    #[test]
    fn cache_why_metrics_has_one_lookups_and_one_lost_tokens_series_a_reason() {
        let mut counts = Counts::default();
        counts.note(&PromptCacheWhy {
            reason: PromptCacheReason::Evicted,
            shared: 40,
            resumed: 0,
        });
        let mut out = String::new();
        counts.render(&mut out, "tensorfold:");
        let mut series = 0usize;
        for line in out.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            series += 1;
            let open = line.find("{reason=\"").unwrap() + "{reason=\"".len();
            let end = line[open..].find('"').unwrap() + open;
            let label = &line[open..end];
            assert!(REASON_VALUES.iter().any(|r| reason_name(*r) == label));
        }
        assert_eq!(series, 2 * REASONS);
        assert!(out.contains("tensorfold:prompt_cache_lookups_total{reason=\"evicted\"} 1\n"));
        assert!(out.contains("tensorfold:prompt_cache_lost_tokens_total{reason=\"evicted\"} 40\n"));
        assert_eq!(counts.lookups.iter().sum::<u64>(), 1);
    }

    /// Port-added: the runtime annotation only inserts the field when a why
    /// was reported, and keeps chat-only message numbering.
    #[test]
    fn cache_why_runtime_annotation_inserts_only_when_reported() {
        let mut runtime = json!({"enable_thinking": false});
        apply(&mut runtime, None, &[], true);
        assert!(runtime.get("prompt_cache").is_none());
        let w = PromptCacheWhy {
            reason: PromptCacheReason::Evicted,
            shared: 5,
            resumed: 0,
        };
        apply(&mut runtime, Some(&w), &[0, 4], true);
        assert_eq!(runtime["prompt_cache"]["reason"], "evicted");
        assert_eq!(runtime["prompt_cache"]["lost"], 5);
        assert_eq!(runtime["prompt_cache"]["message"], 1);
        let mut raw = json!({});
        apply(&mut raw, Some(&w), &[0, 4], false);
        assert!(raw["prompt_cache"].get("message").is_none());
    }
}
