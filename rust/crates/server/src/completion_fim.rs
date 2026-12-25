//! ``suffix`` on /v1/completions: a fill-in-the-middle prompt from the
//! tokenizer's own FIM tokens, and its end tokens.
//!
//! Port of the pure pieces of `zig/src/server/completion_fim.zig` (62
//! lines): the Qwen FIM spellings, the end-token spellings, the request
//! validation wording and the prompt-text assembly. The route-level tokenizer
//! walk (`fimIds` through `encodeMasked`) stays a documented gap.

use serde_json::Value;

/// Qwen's FIM spellings in prefix-suffix-middle order: before the prompt's
/// text, before the suffix, before the reply.
///
/// Upstream: `completion_fim.zig:12  pub const marks`.
pub const MARKS: [&str; 3] = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"];
/// Tokens that end a FIM reply beside the model's own end tokens, where the
/// vocabulary holds them whole.
///
/// Upstream: `completion_fim.zig:14  pub const ends`.
pub const ENDS: [&str; 2] = ["<|fim_pad|>", "<|endoftext|>"];

/// What the request offers the suffix checks: the body's suffix, `echo`, the
/// legacy prompt presence and its text shape, and the tokenizer's support.
pub struct Request<'a> {
    pub suffix: Option<&'a Value>,
    pub echo: bool,
    pub has_legacy_prompt: bool,
    pub prompt_is_text: bool,
    pub has_marks: bool,
    pub encode_masked: bool,
}

/// The suffix text to fill around, or None for an ordinary completion.
///
/// Upstream: `completion_fim.zig:18  pub fn prompt`'s checks.
///
/// # Errors
/// The refusal wording for a bad suffix, suffix with echo, a non-text
/// prompt, or a tokenizer without FIM marks or masked encoding.
pub fn suffix_text<'a>(req: &'a Request<'a>) -> Result<Option<&'a str>, &'static str> {
    let Some(suffix) = req.suffix else {
        return Ok(None);
    };
    let Some(text) = suffix.as_str() else {
        return Err("suffix must be a string or null");
    };
    if text.is_empty() {
        return Ok(None); // nothing follows the cursor: an ordinary completion
    }
    if req.echo {
        return Err(
            "suffix and echo cannot be combined: echo would return the fill-in-the-middle prompt",
        );
    }
    if !req.has_legacy_prompt || !req.prompt_is_text {
        return Err(
            "suffix is supported with a text prompt, not token ids, a list or messages",
        );
    }
    if !req.has_marks {
        return Err(
            "suffix is not supported by this model: its tokenizer has no fill-in-the-middle tokens",
        );
    }
    if !req.encode_masked {
        return Err("suffix is not supported by this model's tokenizer");
    }
    Ok(Some(text))
}

/// The text whose marks wrap the prefix and the suffix, in prefix-suffix-middle order.
///
/// Upstream: `completion_fim.zig:34  fn fimIds`'s concat.
#[must_use]
pub fn fim_text(before: &str, after: &str) -> String {
    format!(
        "{}{}{}{}{}",
        MARKS[0], before, MARKS[1], after, MARKS[2]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `completion_fim_test.zig:215`'s refusal wordings, as a pure validation walk.
    #[test]
    fn completions_suffix_validates_text_prompt_echo_marks_and_masked_encoding() {
        let plain = Request {
            suffix: None,
            echo: false,
            has_legacy_prompt: true,
            prompt_is_text: true,
            has_marks: true,
            encode_masked: true,
        };
        assert_eq!(suffix_text(&plain), Ok(None));
        let empty = json!("");
        let empty_req = Request {
            suffix: Some(&empty),
            ..plain
        };
        assert_eq!(suffix_text(&empty_req), Ok(None));
        let int = json!(3);
        let int_req = Request {
            suffix: Some(&int),
            ..plain
        };
        assert_eq!(suffix_text(&int_req), Err("suffix must be a string or null"));
        let text = json!(" def");
        let ok = Request {
            suffix: Some(&text),
            ..plain
        };
        assert_eq!(suffix_text(&ok), Ok(Some(" def")));
        let with_echo = Request {
            suffix: Some(&text),
            echo: true,
            ..plain
        };
        assert_eq!(
            suffix_text(&with_echo),
            Err("suffix and echo cannot be combined: echo would return the fill-in-the-middle prompt")
        );
        let ids_prompt = Request {
            suffix: Some(&text),
            prompt_is_text: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&ids_prompt),
            Err("suffix is supported with a text prompt, not token ids, a list or messages")
        );
        let messages = Request {
            suffix: Some(&text),
            has_legacy_prompt: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&messages),
            Err("suffix is supported with a text prompt, not token ids, a list or messages")
        );
        let no_marks = Request {
            suffix: Some(&text),
            has_marks: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&no_marks),
            Err("suffix is not supported by this model: its tokenizer has no fill-in-the-middle tokens")
        );
        let no_masked = Request {
            suffix: Some(&text),
            encode_masked: false,
            ..plain
        };
        assert_eq!(
            suffix_text(&no_masked),
            Err("suffix is not supported by this model's tokenizer")
        );
        assert_eq!(
            fim_text("abc", "def"),
            "<|fim_prefix|>abc<|fim_suffix|>def<|fim_middle|>"
        );
        assert_eq!(ENDS, ["<|fim_pad|>", "<|endoftext|>"]);
    }
}
