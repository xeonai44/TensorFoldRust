//! A request's limits as the server enforces them, read from the fields its
//! refusals read: /v1/models and the banner.
//!
//! Port of `zig/src/server/request_limits.zig` (74 lines).

use serde_json::{json, Map, Value};
use tensorfold_engine::{Capability, Info};

/// Upstream: `Limits` (request_limits.zig:8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// images.zig's refusal: `info.vision.max_images` (--vision-max-images);
    /// None: no image input.
    pub images: Option<u32>,
    /// images.zig's refusal: `info.vision.video.max_videos`; None: no video
    /// input.
    pub videos: Option<u32>,
    /// chat.zig's refusal: `info.context_window`, prompt plus reply tokens;
    /// 0: unknown, not checked.
    pub context_window: u32,
    /// A request without max_tokens (--max-tokens): a default, not a limit.
    pub default_output_tokens: i64,
    /// checkFeatures: tool_choice "required" or a named function needs
    /// `.structures`.
    pub tool_choice_required: bool,
}

impl Limits {
    /// The limits an engine's info implies.
    ///
    /// Upstream: `Limits.of` (request_limits.zig:15).
    #[must_use]
    pub fn of(info: &Info, default_max_tokens: i64) -> Limits {
        let vision = info.vision.as_ref();
        Limits {
            images: vision.map(|v| v.max_images()),
            videos: vision.and_then(|v| v.video().map(|o| o.max_videos)),
            context_window: info.context_window,
            default_output_tokens: default_max_tokens,
            tool_choice_required: info.capability(Capability::Structures),
        }
    }

    /// The most reply tokens a request may ask: the window less the shortest
    /// prompt, one token; None when unknown.
    ///
    /// Upstream: `Limits.outputTokens` (request_limits.zig:27).
    #[must_use]
    pub fn output_tokens(self) -> Option<u32> {
        (self.context_window > 0).then(|| self.context_window - 1)
    }

    /// The limits as /v1/models lists them in each entry's capabilities; tools
    /// are always accepted.
    ///
    /// Upstream: `Limits.value` (request_limits.zig:32).
    #[must_use]
    pub fn value(self) -> Value {
        let mut o = Map::new();
        o.insert("max_images_per_request".into(), optional(self.images));
        o.insert("max_videos_per_request".into(), optional(self.videos));
        o.insert(
            "context_window".into(),
            optional((self.context_window > 0).then_some(self.context_window)),
        );
        o.insert("max_output_tokens".into(), optional(self.output_tokens()));
        o.insert(
            "default_output_tokens".into(),
            json!(self.default_output_tokens),
        );
        o.insert("tools".into(), json!(true));
        o.insert(
            "tool_choice_required".into(),
            json!(self.tool_choice_required),
        );
        Value::Object(o)
    }

    /// The banner's line, once at startup.
    ///
    /// Upstream: `Limits.format` (request_limits.zig:45).
    #[must_use]
    pub fn format(self) -> String {
        let count = |n: Option<u32>| match n {
            Some(x) => format!("{x} per request"),
            None => "none".to_string(),
        };
        let context = if self.context_window > 0 {
            format!("{} tokens", self.context_window)
        } else {
            "unknown (not checked)".to_string()
        };
        let reply = match self.output_tokens() {
            Some(n) => format!("{n} tokens"),
            None => "unchecked".to_string(),
        };
        format!(
            "request limits: images {}, videos {}; context {context}; reply at most {reply} ({} without max_tokens); tools accepted, tool_choice \"required\" {}",
            count(self.images),
            count(self.videos),
            self.default_output_tokens,
            if self.tool_choice_required { "too" } else { "refused" },
        )
    }
}

fn optional(n: Option<u32>) -> Value {
    match n {
        Some(x) => json!(x),
        None => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `request_limits.zig:66  test "request limits: a window's
    /// reply limit leaves the one-token prompt, and an unknown window lists
    /// none"`.
    #[test]
    fn request_limits_a_windows_reply_limit_leaves_the_one_token_prompt_and_an_unknown_window_lists_none() {
        let info = Info {
            context_window: 64,
            ..Info::default()
        };
        let l = Limits::of(&info, 16);
        assert_eq!(l.output_tokens(), Some(63));
        assert_eq!(l.images, None);
        assert_eq!(Limits::of(&Info::default(), 16).output_tokens(), None);
        let line = l.format();
        assert_eq!(
            line,
            "request limits: images none, videos none; context 64 tokens; reply at most 63 tokens (16 without max_tokens); tools accepted, tool_choice \"required\" refused"
        );
        let listed = l.value();
        assert_eq!(listed["context_window"], 64);
        assert_eq!(listed["max_output_tokens"], 63);
        assert_eq!(listed["max_images_per_request"], Value::Null);
        assert_eq!(listed["tools"], true);
        assert_eq!(listed["tool_choice_required"], false);
    }
}
