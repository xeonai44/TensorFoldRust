//! The common result of a model family's token-aware full-reply parser.
//!
//! Port of `zig/src/server/native_reply.zig` (16 lines).

use crate::tool_parse::Parsed;

/// A family parser's common result (native_reply.zig:4).
#[derive(Clone, Debug, Default)]
pub struct Result {
    pub content: String,
    pub reasoning: String,
    pub calls: Option<Vec<serde_json::Value>>,
    pub reasoning_tokens: usize,
    pub rejected: bool,
    /// Calls a parser refused and dropped; only Inkling 2 reports them.
    pub rejected_calls: usize,
    /// A bare Inkling 2 reply's envelopes kept as content.
    pub kept: Option<Parsed>,
    /// Inkling 2: no message header before the reply's end or its stop, as a
    /// grammar writes.
    pub bare: bool,
    /// The calls were cut by the token cap: the reply keeps finish_reason
    /// length.
    pub cut_calls: bool,
    /// The last call came from open-envelope cap recovery, not a closed
    /// envelope.
    pub cut_call: Option<serde_json::Map<String, serde_json::Value>>,
    pub open_think: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the field defaults.
    #[test]
    fn the_result_defaults_are_empty() {
        let r = Result::default();
        assert!(r.content.is_empty() && r.reasoning.is_empty());
        assert!(r.calls.is_none() && r.kept.is_none() && r.cut_call.is_none());
        assert!(!r.rejected && !r.bare && !r.cut_calls && !r.open_think);
        assert_eq!(r.rejected_calls, 0);
        assert_eq!(r.reasoning_tokens, 0);
    }
}
