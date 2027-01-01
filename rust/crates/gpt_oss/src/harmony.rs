//! gpt-oss's Harmony channel splitter.
//!
//! Upstream `zig/src/families/gpt_oss/gpt_oss.zig` re-exports
//! `reply_text.parseHarmony` (`zig/src/server/reply_text.zig:326`). The shared
//! host implementation lives in [`tensorfold_core::harmony_text`]; this module
//! re-exports it under the family's name (`parse_harmony`).

pub use tensorfold_core::harmony_text::{
    HARMONY_ANALYSIS, HARMONY_ENDS, HARMONY_FINAL, Harmony, parse_harmony, streaming_visible,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `zig/src/families/gpt_oss/host_test.zig:8` "gpt-oss uses the
    /// existing Harmony splitter for analysis and final channels".
    ///
    /// Labelled adaptation: upstream asserts pointer identity against
    /// `reply_text.parseHarmony`; here the function is re-exported directly
    /// from `tensorfold_core::harmony_text` and its address is compared to
    /// that shared implementation.
    #[test]
    fn gpt_oss_uses_the_existing_harmony_splitter_for_analysis_and_final_channels() {
        let text = "<|start|>assistant<|channel|>analysis<|message|>work<|end|><|start|>assistant<|channel|>final<|message|>42<|return|>";
        let reply = parse_harmony(text);
        assert_eq!(reply.content, "42");
        assert_eq!(reply.reasoning, Some("work"));
        assert!(std::ptr::fn_addr_eq(
            parse_harmony as fn(&str) -> Harmony<'_>,
            tensorfold_core::harmony_text::parse_harmony as fn(&str) -> Harmony<'_>
        ));
        assert_eq!(streaming_visible(text), "42");
    }
}
