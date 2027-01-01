//! Harmony channel splitting: the final and analysis channels of a gpt-oss
//! reply, and the visible part that streams before the reply settles.
//!
//! Port of the host helper in `zig/src/server/reply_text.zig:315-345`
//! (`harmony_final`, `harmony_analysis`, `harmony_ends`, `cutAt`, `Harmony`,
//! `parseHarmony`, `streamingVisible`). Upstream `families/gpt_oss/gpt_oss.zig`
//! re-exports `reply_text.parseHarmony`; the shared implementation lives here
//! so both the family crate and the server can use it without a cycle.

/// The final channel's opener (`reply_text.zig:315`).
pub const HARMONY_FINAL: &str = "<|channel|>final<|message|>";
/// The analysis channel's opener (`reply_text.zig:316`).
pub const HARMONY_ANALYSIS: &str = "<|channel|>analysis<|message|>";
/// Markers that end a Harmony channel's payload (`reply_text.zig:317`).
pub const HARMONY_ENDS: [&str; 4] = ["<|return|>", "<|end|>", "<|call|>", "<|start|>"];

fn cut_at<'a>(text: &'a str, marker: &str) -> &'a str {
    match text.find(marker) {
        Some(at) => &text[..at],
        None => text,
    }
}

/// Harmony's split reply: the final channel as content and the analysis
/// channel as reasoning. Upstream: `reply_text.zig:323  pub const Harmony`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Harmony<'a> {
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
}

/// Harmony's final and analysis channels; other text passes unchanged.
///
/// Upstream: `reply_text.zig:326  pub fn parseHarmony`.
#[must_use]
pub fn parse_harmony(text: &str) -> Harmony<'_> {
    if !text.contains("<|channel|>") {
        return Harmony {
            content: text,
            reasoning: None,
        };
    }
    let mut reasoning: Option<&str> = None;
    if let Some(i) = text.find(HARMONY_ANALYSIS) {
        let mut r = &text[i + HARMONY_ANALYSIS.len()..];
        r = cut_at(r, HARMONY_FINAL);
        for end in HARMONY_ENDS {
            r = cut_at(r, end);
        }
        reasoning = Some(r);
    }
    let Some(f) = text.find(HARMONY_FINAL) else {
        return Harmony {
            content: "",
            reasoning,
        };
    };
    let mut content = &text[f + HARMONY_FINAL.len()..];
    for end in HARMONY_ENDS {
        content = cut_at(content, end);
    }
    Harmony { content, reasoning }
}

/// The part of partly decoded output that should stream.
///
/// Upstream: `reply_text.zig:342  pub fn streamingVisible`.
#[must_use]
pub fn streaming_visible(text: &str) -> &str {
    if !text.contains("<|channel|>") {
        return text;
    }
    parse_harmony(text).content
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: text without a channel marker passes through, an analysis
    /// channel with no final yields empty content, and every end marker cuts.
    #[test]
    fn port_added_plain_text_analysis_only_and_every_end_marker() {
        let plain = "just prose <|return|>";
        assert_eq!(
            parse_harmony(plain),
            Harmony {
                content: plain,
                reasoning: None
            }
        );
        assert_eq!(streaming_visible(plain), plain);
        let analysis_only = "<|channel|>analysis<|message|>work<|end|>";
        assert_eq!(
            parse_harmony(analysis_only),
            Harmony {
                content: "",
                reasoning: Some("work")
            }
        );
        for end in HARMONY_ENDS {
            let text = format!(
                "<|channel|>analysis<|message|>r<|channel|>final<|message|>answer{end}tail"
            );
            let h = parse_harmony(&text);
            assert_eq!(h.content, "answer", "end marker {end}");
            assert_eq!(h.reasoning, Some("r"));
            assert_eq!(streaming_visible(&text), "answer");
        }
    }

    /// Port-added: the analysis payload stops at the final opener and at any
    /// end marker, and the final payload after a missing analysis is kept.
    #[test]
    fn port_added_analysis_stops_at_final_or_end_and_final_without_analysis_keeps_content() {
        let both = "<|channel|>analysis<|message|>thinking<|channel|>final<|message|>42<|return|>";
        assert_eq!(
            parse_harmony(both),
            Harmony {
                content: "42",
                reasoning: Some("thinking")
            }
        );
        let ended =
            "<|channel|>analysis<|message|>thinking<|call|>ignored<|channel|>final<|message|>ok";
        assert_eq!(
            parse_harmony(ended),
            Harmony {
                content: "ok",
                reasoning: Some("thinking")
            }
        );
        let final_only = "<|channel|>final<|message|>ok<|return|>";
        assert_eq!(
            parse_harmony(final_only),
            Harmony {
                content: "ok",
                reasoning: None
            }
        );
    }
}
