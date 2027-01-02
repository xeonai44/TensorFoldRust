//! Embedding input forms flatten into bounded sequences without inventing a
//! model's tokenizer or task prefixes.
//!
//! Port of `zig/src/server/embedding_request.zig` (106 lines; `Format` `:8`,
//! `Parsed` `:9`, `parse` `:12`, `sequence` `:56`, `fits` `:87`, `blank` `:93`,
//! `space` `:97`, `token` `:101`).
//!
//! Labelled adaptations: upstream's `Cx` becomes `Result<_, Refused>`; the
//! `model_text.Text` vtable becomes the safe [`Text`] trait, with the served
//! [`crate::state::Text`] implementing it over the core tokenizer's
//! `encode_special` (add_special true) and `encode` (false); JSON integer
//! checks accept serde_json's signed/unsigned integers and refuse floats,
//! booleans and out-of-range values.

use crate::errors::{Kind, Refused};
use serde_json::Value;
use tensorfold_lanes::embedding::{EmbeddingError, Info};

/// Upstream: `Format` (`embedding_request.zig:8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Float,
    Base64,
}

/// Upstream: `Parsed` (`embedding_request.zig:9`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parsed {
    pub tokens: Vec<u32>,
    pub ends: Vec<u32>,
    pub full_dimensions: u32,
    pub dimensions: u32,
    pub format: Format,
}

/// The tokenizer's refusal, upstream `model_text.Error` (`Template` or
/// `OutOfMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    Template,
    OutOfMemory,
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EncodeError::Template => "Template",
            EncodeError::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for EncodeError {}

/// The tokenizer seam of upstream's `model_text.Text`: encoding with or
/// without the post-processor's specials (`model_text.zig:188`).
pub trait Text {
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, EncodeError>;
}

impl Text for crate::state::Text {
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, EncodeError> {
        Ok(if add_special {
            self.tokenizer.encode_special(text)
        } else {
            self.tokenizer.encode(text)
        })
    }
}

fn refuse(message: impl Into<String>) -> Refused {
    Refused::request(message)
}

/// Upstream: `parse` (`embedding_request.zig:12`).
pub fn parse(
    text: &dyn Text,
    cap: Info<'_>,
    context: u32,
    body: &Value,
) -> Result<Parsed, Refused> {
    if !body.is_object() {
        return Err(refuse("request body must be an object"));
    }
    for key in ["images", "image_url", "audio", "input_audio", "video"] {
        if body.get(key).is_some() {
            return Err(refuse("embedding inputs support text only"));
        }
    }
    let mut format = Format::Float;
    if let Some(value) = body.get("encoding_format") {
        let Some(name) = value.as_str() else {
            return Err(refuse("encoding_format must be float or base64"));
        };
        format = match name {
            "float" => Format::Float,
            "base64" => Format::Base64,
            _ => return Err(refuse("encoding_format must be float or base64")),
        };
    }
    let mut requested: Option<u32> = None;
    if let Some(value) = body.get("dimensions") {
        let parsed = if let Some(n) = value.as_i64() {
            u32::try_from(n).ok().filter(|n| *n != 0)
        } else {
            value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n != 0)
        };
        let Some(n) = parsed else {
            return Err(refuse("dimensions must be a positive integer"));
        };
        requested = Some(n);
    }
    let dimensions = match cap.dimension(requested) {
        Ok(dimensions) => dimensions,
        Err(EmbeddingError::MrlNotDeclared) => {
            return Err(refuse("this model does not declare MRL dimensions"));
        }
        Err(_) => return Err(refuse("dimensions is not supported by this model")),
    };
    let Some(input) = body.get("input") else {
        return Err(refuse("input is required"));
    };
    let mut tokens: Vec<u32> = Vec::new();
    let mut ends: Vec<u32> = Vec::new();
    if input.is_string() {
        sequence(text, cap, context, input, &mut tokens, &mut ends)?;
    } else if let Some(items) = input.as_array() {
        if !items.is_empty() {
            let first = &items[0];
            if is_integer(first) {
                sequence(text, cap, context, input, &mut tokens, &mut ends)?;
            } else if first.is_string() || first.is_array() {
                if items.len() > cap.max_inputs as usize {
                    return Err(refuse("too many embedding inputs"));
                }
                for (i, item) in items.iter().enumerate() {
                    if value_tag(item) != value_tag(first) {
                        return Err(refuse("embedding input forms cannot be mixed"));
                    }
                    if let Some(s) = item.as_str() {
                        if blank(s) {
                            return Err(Refused {
                                kind: Kind::Request,
                                message: format!(
                                    "embedding input at index {i} must not be empty or whitespace only"
                                ),
                                code: None,
                                handover_status: None,
                            });
                        }
                    }
                    sequence(text, cap, context, item, &mut tokens, &mut ends)?;
                }
            } else {
                return Err(refuse("input must contain strings or token IDs"));
            }
        } else {
            return Err(refuse(
                "input must be nonempty text, token IDs, or a batch of either",
            ));
        }
    } else {
        return Err(refuse(
            "input must be nonempty text, token IDs, or a batch of either",
        ));
    }
    Ok(Parsed {
        tokens,
        ends,
        full_dimensions: cap.dimensions,
        dimensions,
        format,
    })
}

fn is_integer(value: &Value) -> bool {
    value.is_i64() || value.is_u64()
}

fn value_tag(value: &Value) -> u8 {
    match value {
        Value::String(_) => 0,
        Value::Array(_) => 1,
        Value::Bool(_) => 2,
        Value::Null => 3,
        Value::Number(_) => 4,
        Value::Object(_) => 5,
    }
}

/// Upstream: `sequence` (`embedding_request.zig:56`).
fn sequence(
    text: &dyn Text,
    cap: Info<'_>,
    context: u32,
    input: &Value,
    tokens: &mut Vec<u32>,
    ends: &mut Vec<u32>,
) -> Result<(), Refused> {
    if ends.len() >= cap.max_inputs as usize {
        return Err(refuse("too many embedding inputs"));
    }
    let at = tokens.len();
    if let Some(s) = input.as_str() {
        if blank(s) {
            return Err(refuse(
                "embedding text must not be empty or whitespace only",
            ));
        }
        let ids = text
            .encode(s, true)
            .map_err(|_| refuse("the tokenizer cannot encode this embedding input"))?;
        fits(context, ids.len())?;
        for id in ids {
            token(cap, id, tokens)?;
        }
    } else if let Some(items) = input.as_array() {
        fits(context, items.len())?;
        for item in items {
            if !is_integer(item) {
                return Err(refuse("token IDs must be integers"));
            }
            let parsed = item
                .as_i64()
                .and_then(|n| u32::try_from(n).ok())
                .or_else(|| item.as_u64().and_then(|n| u32::try_from(n).ok()));
            let Some(id) = parsed else {
                return Err(refuse("token ID is outside the vocabulary"));
            };
            token(cap, id, tokens)?;
        }
    } else {
        return Err(refuse("each embedding input must be text or token IDs"));
    }
    let count = tokens.len() - at;
    if count == 0 {
        return Err(refuse("embedding input must contain tokens"));
    }
    ends.push(tokens.len() as u32);
    Ok(())
}

/// One input longer than the context is refused as such, before the batch's
/// own limit. Upstream: `fits` (`embedding_request.zig:87`).
fn fits(context: u32, count: usize) -> Result<(), Refused> {
    if context > 0 && count > context as usize {
        return Err(Refused::context_length(format!(
            "the input ({count} tokens) is longer than the model's context length ({context} tokens)"
        )));
    }
    Ok(())
}

/// Empty or whitespace only, by Python's str.isspace (as SGLang strips):
/// nothing to embed; invalid UTF-8 is not blank (Rust's `&str` is valid
/// UTF-8). Upstream: `blank` (`embedding_request.zig:93`) + `space` (`:97`).
fn blank(s: &str) -> bool {
    s.chars().all(space)
}

fn space(c: char) -> bool {
    matches!(
        c as u32,
        0x09..=0x0d
            | 0x1c..=0x20
            | 0x85
            | 0xa0
            | 0x1680
            | 0x2000..=0x200a
            | 0x2028
            | 0x2029
            | 0x202f
            | 0x205f
            | 0x3000
    )
}

/// Upstream: `token` (`embedding_request.zig:101`).
fn token(cap: Info<'_>, id: u32, tokens: &mut Vec<u32>) -> Result<(), Refused> {
    if id >= cap.vocabulary {
        return Err(refuse("token ID is outside the vocabulary"));
    }
    // the input's own length was checked before: here only the whole batch can
    // pass the admitted tokens
    if tokens.len() >= cap.max_batch_tokens as usize {
        return Err(Refused {
            kind: Kind::Request,
            message: format!(
                "the embedding batch exceeds the admitted {} tokens",
                cap.max_batch_tokens
            ),
            code: None,
            handover_status: None,
        });
    }
    tokens.push(id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ByteText;

    impl Text for ByteText {
        fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, EncodeError> {
            Ok(text.bytes().map(u32::from).collect())
        }
    }

    const CAP: Info<'static> = Info {
        dimensions: 3,
        vocabulary: 256,
        max_batch_tokens: 8,
        max_inputs: 4,
        mrl_dimensions: &[1, 2],
        mrl_min: 0,
    };

    #[test]
    fn strings_and_token_batches_retain_exact_sequence_boundaries() {
        // upstream embedding_protocol_test.zig:48
        for body in [r#"{"input":"abc"}"#, r#"{"input":[97,98,99]}"#] {
            let value: Value = serde_json::from_str(body).unwrap();
            let got = parse(&ByteText, CAP, 4, &value).unwrap();
            assert_eq!(got.tokens, vec![97, 98, 99]);
            assert_eq!(got.ends, vec![3]);
            assert_eq!(got.dimensions, 3);
        }
        for body in [r#"{"input":["a","bc"]}"#, r#"{"input":[[97],[98,99]]}"#] {
            let value: Value = serde_json::from_str(body).unwrap();
            let got = parse(&ByteText, CAP, 4, &value).unwrap();
            assert_eq!(got.tokens, vec![97, 98, 99]);
            assert_eq!(got.ends, vec![1, 3]);
        }
    }

    #[test]
    fn invalid_forms_limits_media_and_undeclared_mrl_refuse() {
        // upstream embedding_protocol_test.zig:65
        let bad = [
            "{}",
            r#"{"input":null}"#,
            r#"{"input":""}"#,
            r#"{"input":[]}"#,
            r#"{"input":[[]]}"#,
            r#"{"input":[true]}"#,
            r#"{"input":[1.0]}"#,
            r#"{"input":[-1]}"#,
            r#"{"input":[256]}"#,
            r#"{"input":[4294967296]}"#,
            r#"{"input":["a",1]}"#,
            r#"{"input":[[1],"a"]}"#,
            r#"{"input":"abcde"}"#,
            r#"{"input":[[1,2,3,4],[5,6,7,8],[9]]}"#,
            r#"{"input":["a","b","c","d","e"]}"#,
            r#"{"input":[1],"images":["x"]}"#,
            r#"{"input":[1],"dimensions":0}"#,
            r#"{"input":[1],"dimensions":4}"#,
            r#"{"input":[1],"dimensions":true}"#,
            r#"{"input":[1],"dimensions":1.0}"#,
            r#"{"input":[1],"dimensions":4294967296}"#,
            r#"{"input":[1],"encoding_format":"bytes"}"#,
        ];
        for body in bad {
            let value: Value = serde_json::from_str(body).unwrap();
            let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
            assert_eq!(err.status(), 400, "{body}");
        }
        let plain = Info {
            mrl_dimensions: &[],
            ..CAP
        };
        let value: Value = serde_json::from_str(r#"{"input":[1],"dimensions":3}"#).unwrap();
        assert!(parse(&ByteText, plain, 4, &value).is_err());
    }

    #[test]
    fn whitespace_only_text_is_refused_with_its_index_and_long_inputs_name_their_length() {
        // upstream embedding_protocol_test.zig:121
        let value: Value = serde_json::from_str("{\"input\":\" \\t\\n\"}").unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(
            err.message,
            "embedding text must not be empty or whitespace only"
        );
        let value: Value = serde_json::from_str(r#"{"input":["a","  "]}"#).unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(
            err.message,
            "embedding input at index 1 must not be empty or whitespace only"
        );
        // the context is 4 tokens here: a 5-token input names itself, not the batch
        let value: Value = serde_json::from_str(r#"{"input":"abcde"}"#).unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(err.kind, Kind::ContextLength);
        assert_eq!(
            err.message,
            "the input (5 tokens) is longer than the model's context length (4 tokens)"
        );
        let value: Value = serde_json::from_str(r#"{"input":[1,2,3,4,5]}"#).unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(err.kind, Kind::ContextLength);
        // past both the context (4) and the batch (8): the input's own length is
        // what is refused, counted whole
        let value: Value = serde_json::from_str(r#"{"input":"abcdefghi"}"#).unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(
            err.message,
            "the input (9 tokens) is longer than the model's context length (4 tokens)"
        );
        let value: Value = serde_json::from_str(r#"{"input":[1,2,3,4,5,6,7,8,9]}"#).unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(
            err.message,
            "the input (9 tokens) is longer than the model's context length (4 tokens)"
        );
        // Unicode spaces are spaces, as Python's strip() takes them; a letter among them is text
        let value: Value = serde_json::from_str("{\"input\":\"\\u00a0\\u2003\\u3000\"}").unwrap();
        assert!(parse(&ByteText, CAP, 4, &value).is_err());
        let value: Value = serde_json::from_str("{\"input\":[\"a\",\"\\u2003\"]}").unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(
            err.message,
            "embedding input at index 1 must not be empty or whitespace only"
        );
        let value: Value = serde_json::from_str("{\"input\":\"\\u00a0a\"}").unwrap();
        parse(&ByteText, CAP, 4, &value).unwrap();
        // inputs within the context that together pass the batch's 8 tokens
        let value: Value = serde_json::from_str(r#"{"input":["abcd","efgh","i"]}"#).unwrap();
        let err = parse(&ByteText, CAP, 4, &value).unwrap_err();
        assert_eq!(
            err.message,
            "the embedding batch exceeds the admitted 8 tokens"
        );
        let value: Value = serde_json::from_str(r#"{"input":["abcd","efgh"]}"#).unwrap();
        let full = parse(&ByteText, CAP, 4, &value).unwrap();
        assert_eq!(full.tokens.len(), 8);
    }
}
