//! Host walk for the Harmony channel splitter.
//!
//! Mirrors `zig/src/families/gpt_oss/host_test.zig:12` ("gpt-oss uses the
//! existing Harmony splitter for analysis and final channels") against the
//! canonical Rust port of `zig/src/server/reply_text.zig:326 parseHarmony`.
//! Labelled adaptation: upstream's `gpt_oss.zig:8` re-exports
//! `reply_text.parseHarmony` by pointer identity; Rust keeps the server
//! crate's `reply_text::parse_harmony` as that single function because the
//! host-only `tensorfold-gpt-oss` crate has no dependency on the server.

use crate::reply_text::{parse_harmony, streaming_visible};

/// Mirrors gpt-oss `host_test.zig:12`.
#[test]
fn gpt_oss_uses_the_harmony_splitter_for_analysis_and_final_channels() {
    let text = "<|start|>assistant<|channel|>analysis<|message|>work<|end|><|start|>assistant<|channel|>final<|message|>42<|return|>";
    let reply = parse_harmony(text);
    assert_eq!(reply.content, "42");
    assert_eq!(reply.reasoning, Some("work"));
}

/// Port-added boundary walks for reply_text.zig:326/342.
#[test]
fn harmony_passes_plain_text_and_stops_answer_at_channel_ends() {
    assert_eq!(parse_harmony("plain answer").content, "plain answer");
    assert_eq!(parse_harmony("plain answer").reasoning, None);
    let final_text = "<|channel|>final<|message|>42<|call|>tail";
    assert_eq!(parse_harmony(final_text).content, "42");
    assert_eq!(parse_harmony(final_text).reasoning, None);
    let analysis_only = "<|channel|>analysis<|message|>work<|return|>";
    let got = parse_harmony(analysis_only);
    assert_eq!(got.content, "");
    assert_eq!(got.reasoning, Some("work"));
    assert_eq!(streaming_visible(final_text), "42");
    assert_eq!(streaming_visible("plain answer"), "plain answer");
}
