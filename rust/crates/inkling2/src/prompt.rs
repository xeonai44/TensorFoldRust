//! A text prompt as Inkling 2 Small's chat template renders it, and its ids
//! and text through the tokenizer.
//!
//! Port of `zig/src/families/inkling2/prompt.zig` (53 lines). Upstream has no
//! `prompt_test.zig`; the prompt module is exercised by `template_test.zig`
//! (3 tests) and `tokenizer_test.zig` (4 tests), all mirrored below.
//!
//! Labelled adaptations:
//! - Rust's template core (`tensorfold_core::template::engine`) is the port of
//!   `zig/src/core/template.zig`, so `render` takes a `&Compiled` and returns
//!   an owned `Vec<u8>` (no arena allocator parameter).
//! - The tokenizer core (`tensorfold_core::Tokenizer`) wraps the `tokenizers`
//!   crate per ADR-003; its `encode`/`decode` are infallible, so [`encode`]
//!   and [`decode`] return owned values directly instead of Zig error unions.
//!   The `overrideSplit` control walk rewrites the copied fixture JSON's Split
//!   regex to `[\s\S]` (no Rust `Tokenizer::overrideSplit` surface).
//! - Upstream's `TF_INKLING2_CKPT`-gated walks skip (return early) when the
//!   variable is unset, as upstream returns `error.SkipZigTest`.

use tensorfold_core::Tokenizer;
use tensorfold_core::template::engine as template;

/// One user turn, an optional system turn before it, and the thinking effort
/// the template writes.
///
/// Upstream: `prompt.zig:7  pub const Request`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request<'a> {
    pub user: &'a str,
    pub system: Option<&'a str>,
    /// A name (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) or
    /// a number from 0 to 0.99; `None`: the template's own 0.9.
    pub effort: Option<&'a str>,
}

/// Whether effort text is a plain decimal (digits, sign, point, exponent)
/// rather than a name or Zig-only number syntax.
///
/// Upstream: `prompt.zig:15  fn plainNumber`.
fn plain_number(e: &str) -> bool {
    !e.is_empty()
        && e.bytes()
            .all(|ch| ch.is_ascii_digit() || matches!(ch, b'.' | b'e' | b'E' | b'+' | b'-'))
}

/// The rendered prompt: the template's text for `req`; the template's own
/// refusal lands in `diag`.
///
/// Upstream: `prompt.zig:22  pub fn render`.
///
/// # Errors
/// [`template::Error::TemplateFailed`] for the template's own refusals.
pub fn render(
    compiled: &template::Compiled,
    req: Request<'_>,
    diag: Option<&mut template::Diag>,
) -> Result<Vec<u8>, template::Error> {
    let mut msgs: Vec<serde_json::Value> = Vec::with_capacity(2);
    if let Some(s) = req.system {
        msgs.push(serde_json::json!({ "role": "system", "content": s }));
    }
    msgs.push(serde_json::json!({ "role": "user", "content": req.user }));
    let mut context = serde_json::Map::new();
    if let Some(e) = req.effort {
        let parsed: Option<f64> = if plain_number(e) {
            e.parse::<f64>().ok()
        } else {
            None
        };
        let v = match parsed {
            Some(x) if x.is_finite() => serde_json::Value::from(x),
            _ => serde_json::Value::String(e.to_owned()),
        };
        context.insert("reasoning_effort".to_owned(), v);
    }
    template::render(
        compiled,
        &serde_json::Value::Array(msgs),
        &serde_json::Value::Null,
        &serde_json::Value::Object(context),
        true,
        diag,
    )
}

/// Token ids of `text`: the tokenizer applied to a rendered prompt as the
/// reference does, no post-processor tokens.
///
/// Upstream: `prompt.zig:46  pub fn encode`.
#[must_use]
pub fn encode(tok: &Tokenizer, text: &str) -> Vec<u32> {
    tok.encode(text)
}

/// The text of `ids`, special tokens spelled out.
///
/// Upstream: `prompt.zig:51  pub fn decode`.
#[must_use]
pub fn decode(tok: &Tokenizer, ids: &[u32]) -> String {
    tok.decode(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    const JINJA: &str = include_str!("../tests/fixtures/chat_template.jinja");
    const CASES_JSON: &str = include_str!("../tests/fixtures/prompt_cases.json");
    const MINI_CASES_JSON: &str = include_str!("../tests/fixtures/mini_cases.json");

    fn mini_tokenizer_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("mini_tokenizer.json")
    }

    /// The effort a case passed the reference, as the text `prompt::Request`
    /// takes: a name, or a number written out.
    ///
    /// Upstream: `template_test.zig:11  pub fn effortText`.
    fn effort_text(v: Option<&Value>) -> Option<String> {
        let e = v?;
        match e {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Some(i.to_string())
                } else if let Some(u) = n.as_u64() {
                    Some(u.to_string())
                } else {
                    Some(n.as_f64().expect("json number").to_string())
                }
            }
            _ => panic!("BadCase"),
        }
    }

    fn ids(v: &Value) -> Vec<u32> {
        v.as_array()
            .expect("ids array")
            .iter()
            .map(|x| x.as_u64().expect("id") as u32)
            .collect()
    }

    /// Upstream: `template_test.zig:26`.
    #[test]
    fn every_reference_prompt_is_rendered_byte_for_byte_thinking_effort_names_and_numbers_included()
    {
        let doc: Value = serde_json::from_str(CASES_JSON).unwrap();
        let compiled = template::compile(JINJA.as_bytes(), None).unwrap();
        let cases = doc["chat"].as_array().unwrap();
        assert!(cases.len() >= 20);
        for c in cases {
            let effort = effort_text(c.get("effort"));
            let req = Request {
                user: c["user"].as_str().unwrap(),
                system: c.get("system").and_then(Value::as_str),
                effort: effort.as_deref(),
            };
            let got = render(&compiled, req, None).unwrap();
            assert_eq!(c["prompt"].as_str().unwrap().as_bytes(), got.as_slice());
        }
    }

    /// Upstream: `template_test.zig:44`.
    #[test]
    fn the_template_raises_for_an_unknown_effort_one_out_of_range_and_text_that_is_no_plain_decimal_as_the_reference_does()
     {
        let compiled = template::compile(JINJA.as_bytes(), None).unwrap();
        for bad in [
            "turbo",
            "1.5",
            "-0.1",
            "nan",
            "inf",
            "-infinity",
            "0x1p-1",
            "0.5_5",
        ] {
            let mut diag = template::Diag::default();
            let got = render(
                &compiled,
                Request {
                    user: "hi",
                    system: None,
                    effort: Some(bad),
                },
                Some(&mut diag),
            );
            assert!(matches!(got, Err(template::Error::TemplateFailed)));
            assert!(diag.raised, "{bad}: {}", diag.msg);
        }
    }

    /// Upstream: `template_test.zig:55`.
    #[test]
    fn the_template_refuses_an_audio_part_by_name_and_an_image_part_outside_a_user_or_tool_message()
    {
        let compiled = template::compile(JINJA.as_bytes(), None).unwrap();
        let audio = "Inkling 2 does not accept audio input";
        let cases = [
            (
                "[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"input_audio\":{}}]}]",
                audio,
            ),
            (
                "[{\"role\":\"user\",\"content\":[{\"type\":\"audio_url\"}]}]",
                audio,
            ),
            (
                "[{\"role\":\"user\",\"content\":[{\"type\":\"audio\"}]}]",
                audio,
            ),
            (
                "[{\"role\":\"assistant\",\"content\":[{\"type\":\"image_url\"}]}]",
                "Image content is only supported for user and tool messages",
            ),
        ];
        for (messages, message) in cases {
            let parsed: Value = serde_json::from_str(messages).unwrap();
            let mut diag = template::Diag::default();
            let got = template::render(
                &compiled,
                &parsed,
                &Value::Null,
                &Value::Object(serde_json::Map::new()),
                true,
                Some(&mut diag),
            );
            assert!(matches!(got, Err(template::Error::TemplateFailed)));
            assert!(diag.raised);
            assert!(
                diag.msg.contains(message),
                "{} did not contain {message}",
                diag.msg
            );
        }
    }

    fn load_ckpt() -> Option<Tokenizer> {
        let path = std::env::var_os("TF_INKLING2_CKPT")?;
        Some(Tokenizer::open(Path::new(&path)).unwrap())
    }

    /// Upstream: `tokenizer_test.zig:22` (gated by `TF_INKLING2_CKPT`).
    #[test]
    fn rendered_prompts_encode_to_the_references_ids_and_decode_back_to_the_prompt() {
        let Some(tok) = load_ckpt() else {
            return;
        };
        let doc: Value = serde_json::from_str(CASES_JSON).unwrap();
        let compiled = template::compile(JINJA.as_bytes(), None).unwrap();
        for c in doc["chat"].as_array().unwrap() {
            let effort = effort_text(c.get("effort"));
            let req = Request {
                user: c["user"].as_str().unwrap(),
                system: c.get("system").and_then(Value::as_str),
                effort: effort.as_deref(),
            };
            let text = render(&compiled, req, None).unwrap();
            let got = encode(&tok, std::str::from_utf8(&text).unwrap());
            assert_eq!(ids(&c["ids"]), got);
            let decoded = decode(&tok, &got);
            assert_eq!(c["decoded"].as_str().unwrap(), decoded);
            assert_eq!(std::str::from_utf8(&text).unwrap(), decoded);
        }
    }

    /// Upstream: `tokenizer_test.zig:46` (gated by `TF_INKLING2_CKPT`).
    #[test]
    fn plain_text_encodes_to_the_references_ids_with_no_template() {
        let Some(tok) = load_ckpt() else {
            return;
        };
        let doc: Value = serde_json::from_str(CASES_JSON).unwrap();
        for c in doc["raw"].as_array().unwrap() {
            let got = encode(&tok, c["text"].as_str().unwrap());
            assert_eq!(ids(&c["ids"]), got);
            assert_eq!(c["decoded"].as_str().unwrap(), decode(&tok, &got));
        }
    }

    /// Upstream: `tokenizer_test.zig:63` (cut tokenizer, always run).
    #[test]
    fn the_checkpoints_split_regex_added_tokens_and_byte_alphabet_encode_to_the_references_ids() {
        let tok = Tokenizer::open(&mini_tokenizer_path()).unwrap();
        let doc: Value = serde_json::from_str(MINI_CASES_JSON).unwrap();
        let cases = doc["cases"].as_array().unwrap();
        assert!(cases.len() >= 14);
        for c in cases {
            let got = encode(&tok, c["text"].as_str().unwrap());
            assert_eq!(ids(&c["ids"]), got);
            assert_eq!(c["decoded"].as_str().unwrap(), decode(&tok, &got));
        }
    }

    /// Upstream: `tokenizer_test.zig:79` (control, adapted to the reference
    /// tokenizer by rewriting the fixture's Split regex).
    #[test]
    fn control_another_split_regex_changes_the_cut_tokenizers_ids_so_the_equality_above_is_not_vacuous()
     {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let mut doc: Value =
            serde_json::from_str(&std::fs::read_to_string(mini_tokenizer_path()).unwrap()).unwrap();
        doc["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            Value::String("[\\s\\S]".to_owned());
        let tmp = std::env::temp_dir().join(format!(
            "tf-inkling2-prompt-control-{}-{}.json",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&tmp, serde_json::to_vec(&doc).unwrap()).unwrap();
        let tok = Tokenizer::open(&tmp).unwrap();
        let cases_doc: Value = serde_json::from_str(MINI_CASES_JSON).unwrap();
        let mut differing: usize = 0;
        for c in cases_doc["cases"].as_array().unwrap() {
            let got = encode(&tok, c["text"].as_str().unwrap());
            differing += usize::from(ids(&c["ids"]) != got);
        }
        let _ = std::fs::remove_file(&tmp);
        assert!(differing >= 1);
    }
}
