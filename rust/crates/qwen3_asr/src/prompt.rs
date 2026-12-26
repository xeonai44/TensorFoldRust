//! The package's ASR prompt: chat_template.json with one audio part.
//!
//! Port of `zig/src/families/qwen3_asr/prompt.zig` (31 lines).

/// Upstream: `prompt.zig:4` .. `prompt.zig:5`.
pub const AUDIO_PAD: &str = "<|audio_pad|>";
pub const ASR_TEXT: &str = "<asr_text>";

/// The prompt text for a clip of `rows` audio rows: an empty system turn,
/// the audio, the assistant's turn opened.
/// Upstream: `prompt.zig:8  pub fn text`.
#[must_use]
pub fn text(rows: usize, context: &str, language: Option<&str>) -> String {
    let mut out = String::new();
    out.push_str("<|im_start|>system\n");
    out.push_str(context);
    out.push_str("<|im_end|>\n<|im_start|>user\n<|audio_start|>");
    for _ in 0..rows {
        out.push_str(AUDIO_PAD);
    }
    out.push_str("<|audio_end|><|im_end|>\n<|im_start|>assistant\n");
    if let Some(l) = language {
        out.push_str("language ");
        out.push_str(l);
        out.push_str(ASR_TEXT);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `prompt.zig:24`.
    #[test]
    fn the_templates_turns_around_the_audio_rows_and_a_forced_language() {
        let t = text(2, "", None);
        assert_eq!(
            t,
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        );
        let f = text(0, "", Some("English"));
        assert!(f.ends_with("assistant\nlanguage English<asr_text>"));
    }
}
