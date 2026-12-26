//! Single-call tool policy and streamed prose tag filter
//! (`parallel_tool_calls: false`).
//!
//! Port of `zig/src/server/tool_policy.zig` (181 lines). The host-testable
//! filter and policy already live in [`crate::tool_stream`] (ported with the
//! streamer that uses them); this module exposes the two pure tag helpers
//! beside them and pins the policy's public behavior.

pub use crate::tool_stream::{call_tag, name_like, Policy, TextFilter};

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tool_policy.zig:7  fn nameLike` — a name starts with an
    /// ASCII letter or `_`, then ASCII alphanumerics, `_`, `.`, `-` or any
    /// non-ASCII byte.
    #[test]
    fn name_like_accepts_the_tool_name_shape() {
        assert!(name_like("lookup"));
        assert!(name_like("_private"));
        assert!(name_like("a.b-c_1"));
        assert!(name_like("caf\u{e9}"));
        assert!(!name_like(""));
        assert!(!name_like("1tool"));
        assert!(!name_like("tool name"));
        assert!(!name_like("tool:call"));
        assert!(!name_like(" tool"));
    }

    /// Upstream: `tool_policy.zig:14  pub fn callTag` — `(?:NAME:)?tool_call`,
    /// any case.
    #[test]
    fn call_tag_matches_tool_call_with_an_optional_name_prefix() {
        assert!(call_tag("tool_call"));
        assert!(call_tag("TOOL_CALL"));
        assert!(call_tag("x:tool_call"));
        assert!(call_tag("my-tool:Tool_Call"));
        assert!(!call_tag(""));
        assert!(!call_tag("tool_call:x"));
        assert!(!call_tag(":tool_call"));
        assert!(!call_tag("bad name:tool_call"));
        assert!(!call_tag("tool"));
    }

    /// Port-added: the policy's pure surface — maxCalls, text/flush, content
    /// and parsedContent with whole envelopes kept and unclosed ones hidden.
    #[test]
    fn policy_keeps_one_call_and_filters_prose_envelopes() {
        let mut parallel = Policy::new(false);
        assert_eq!(parallel.max_calls(), None);
        assert_eq!(parallel.text("a <tool_call>x</tool_call> b"), "a <tool_call>x</tool_call> b");
        assert_eq!(parallel.flush(), "");
        assert_eq!(parallel.content("<tool_call>x</tool_call>"), "<tool_call>x</tool_call>");
        assert_eq!(
            parallel.parsed_content("<tool_call>x</tool_call>"),
            "<tool_call>x</tool_call>"
        );

        let single = Policy::new(true);
        assert_eq!(single.max_calls(), Some(1));
        // both content and parsed_content hide the envelope from prose
        // after a closed envelope the filter defers later prose until the
        // reply's final content (upstream's `deferred` behavior)
        assert_eq!(single.content("hi <tool_call>{\"name\":\"x\"}</tool_call> there"), "hi ");
        // parsed_content keeps a whole envelope because it is a parsed call
        assert_eq!(
            single.parsed_content("hi <tool_call>{\"name\":\"x\"}</tool_call> there"),
            "hi <tool_call>{\"name\":\"x\"}</tool_call> there"
        );
        // an unclosed envelope stays hidden
        assert_eq!(single.content("hi <tool_call>{\"name\""), "hi ");
        // streamed partial tag is held until the next delta
        let mut p = Policy::new(true);
        assert_eq!(p.text("before <tool_c"), "before ");
        assert_eq!(p.text("all>x</tool_call>after"), "");
        assert_eq!(p.flush(), "");
        // text without a tag passes through as it arrives
        let mut p = Policy::new(true);
        assert_eq!(p.text("plain "), "plain ");
        assert_eq!(p.text("words"), "words");
        assert_eq!(p.flush(), "");
        assert_eq!(single.kept(" done", " done"), None);
        assert_eq!(single.kept(" kept more", " kept"), Some(" more"));
    }
}
